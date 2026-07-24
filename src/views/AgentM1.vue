<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import {
  AgentApiError,
  bootstrapAgent,
  configureBailianProvider,
  confirmAgentFile,
  confirmAllRequirements,
  confirmFinalText,
  createAgentSession,
  deleteBailianConfiguration,
  deleteSavedProject,
  editResumeDraft,
  exportResumePdf,
  generateOptimizationPlan,
  generateTargetedResume,
  getAgentSession,
  getBailianSetupStatus,
  grantBailianSyntheticEvalConsent,
  lockOptimizationPlan,
  listSavedProjects,
  openSavedProject,
  parseSyntheticAgentFile,
  prepareBailianSyntheticSmoke,
  prepareClarificationQuestionsEvalWave,
  prepareExtractRequirementsEvalWave,
  prepareMatchRequirementsEvalWave,
  prepareOptimizationPlanEvalPreview,
  prepareResumeEvidenceEvalWave,
  prepareReviewerEvalPreview,
  prepareSyntheticSixStepEvalContract,
  prepareSyntheticSixStepExecutionEnvelope,
  runSyntheticSixStepRecoveryDrill,
  runSyntheticSingleCaseExecutorDrill,
  runSyntheticNodeExecutionControlDrill,
  runSyntheticNodeTransactionDrill,
  prepareSingleNodeCanaryPreview,
  prepareSingleNodeCanaryExecution,
  runSingleNodeCanary,
  prepareSingleCaseSixStepLivePreflight,
  prepareSingleCaseExecutionBootstrapPreview,
  commitSingleCaseCheckpointHandoff,
  prepareSingleCaseNextNodeExecution,
  runSingleCaseNextNode,
  prepareSingleCaseMatchNodeExecution,
  runSingleCaseMatchNode,
  prepareSingleCaseScoreNodeExecution,
  runSingleCaseScoreNode,
  prepareSingleCaseQuestionsNodePreflight,
  prepareSingleCaseQuestionsNodeExecution,
  runSingleCaseQuestionsNode,
  prepareSingleCaseFirstAnswerPreflight,
  prepareTargetedResumeEvalPreview,
  prepareUserEvidenceEvalWave,
  reopenClarificationQuestion,
  retryDefensePack,
  revokeBailianConsent,
  runBailianSyntheticSmoke,
  runClarificationQuestionsEvalWave,
  runExtractRequirementsEvalWave,
  runMatchRequirementsEvalWave,
  runOptimizationPlanEvalWave,
  runResumeEvidenceEvalWave,
  runReviewerEvalWave,
  runTargetedResumeEvalWave,
  runResumeReview,
  runUserEvidenceEvalWave,
  saveAgentProject,
  startClarification,
  submitClarificationRound,
  submitOptimizationDecisions,
  submitReopenedClarificationAnswer,
  submitSyntheticMaterials,
} from '../services/agent'
import type { ClarificationAnswerPayload } from '../services/agent'
import type {
  AgentSession,
  BailianSetupStatus,
  BailianSmokePreview,
  ClarificationQuestionsEvalWavePreview,
  ExtractRequirementsEvalWavePreview,
  MatchRequirementsEvalWavePreview,
  OptimizationPlanEvalPreview,
  ResumeEvidenceEvalWavePreview,
  ReviewerEvalPreview,
  SyntheticSixStepEvalContractPreview,
  SyntheticSixStepExecutionEnvelopePreview,
  SyntheticSixStepRecoveryDrillResult,
  SyntheticSingleCaseExecutorDrillResult,
  SyntheticNodeExecutionControlDrillResult,
  SyntheticNodeTransactionDrillResult,
  SingleNodeCanaryPreview,
  SingleNodeCanaryExecutionPreview,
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
  TargetedResumeEvalPreview,
  UserEvidenceEvalWavePreview,
  ClarificationQuestion,
  ClarificationQuestionSet,
  ExperienceLevel,
  FileImportPreview,
  MatchStatus,
  OptimizationDecisionKind,
  OptimizationPlanAction,
  PdfRenderSettings,
  SavedProjectSummary,
  ToolCertificationRecord,
} from '../types/agent'

const SYNTHETIC_JOB =
  '合成岗位：要求熟练使用 Python、FastAPI、Docker 和 Git；有单元测试经验优先。'
const SYNTHETIC_RESUME =
  '合成候选人：使用 Python 编写课程数据处理程序，并核对了合成数据输出。'

interface AnswerDraft {
  experienceLevel: ExperienceLevel | ''
  rawText: string
  task: string
  actions: string
  toolsOrMethods: string
  challenge: string
  result: string
  decisions: string
  collaborationBoundaries: string
}

interface DecisionDraft {
  kind: OptimizationDecisionKind | ''
  editedText: string
}

type MaterialTarget = 'job' | 'resume'

const session = ref<AgentSession | null>(null)
const jobDescription = ref(SYNTHETIC_JOB)
const resumeText = ref(SYNTHETIC_RESUME)
const syntheticAcknowledged = ref(false)
const jobFilePreview = ref<FileImportPreview | null>(null)
const resumeFilePreview = ref<FileImportPreview | null>(null)
const savedProjects = ref<SavedProjectSummary[]>([])
const currentSavedProject = ref<SavedProjectSummary | null>(null)
const recoveryLimitAcknowledged = ref(false)
const busy = ref(true)
const errorMessage = ref('')
const answerDrafts = ref<Record<string, AnswerDraft>>({})
const skippedQuestionDrafts = ref<Record<string, boolean>>({})
const decisionDrafts = ref<Record<string, DecisionDraft>>({})
const claimEditDrafts = ref<Record<string, string>>({})
const finalTextConfirmed = ref(false)
const missingDefensePackAccepted = ref(false)
const unreviewedExportAcknowledged = ref(false)
const providerSetup = ref<BailianSetupStatus | null>(null)
const providerBusy = ref(false)
const providerError = ref('')
const providerWorkspaceId = ref('')
const providerApiKey = ref('')
const providerSmokePreview = ref<BailianSmokePreview | null>(null)
const providerSmokeConfirmed = ref(false)
const providerEvalPreview = ref<ExtractRequirementsEvalWavePreview | null>(null)
const providerEvalConfirmed = ref(false)
const providerEvidenceEvalPreview = ref<ResumeEvidenceEvalWavePreview | null>(null)
const providerEvidenceEvalConfirmed = ref(false)
const providerMatchEvalPreview = ref<MatchRequirementsEvalWavePreview | null>(null)
const providerMatchEvalConfirmed = ref(false)
const providerClarificationEvalPreview = ref<ClarificationQuestionsEvalWavePreview | null>(null)
const providerClarificationEvalConfirmed = ref(false)
const providerUserEvidenceEvalPreview = ref<UserEvidenceEvalWavePreview | null>(null)
const providerUserEvidenceEvalConfirmed = ref(false)
const providerOptimizationPlanEvalPreview = ref<OptimizationPlanEvalPreview | null>(null)
const providerOptimizationPlanEvalConfirmed = ref(false)
const providerTargetedResumeEvalPreview = ref<TargetedResumeEvalPreview | null>(null)
const providerTargetedResumeEvalConfirmed = ref(false)
const providerReviewerEvalPreview = ref<ReviewerEvalPreview | null>(null)
const providerReviewerEvalConfirmed = ref(false)
const providerSixStepEvalContract = ref<SyntheticSixStepEvalContractPreview | null>(null)
const providerSixStepExecutionEnvelope = ref<SyntheticSixStepExecutionEnvelopePreview | null>(null)
const providerSixStepRecoveryDrill = ref<SyntheticSixStepRecoveryDrillResult | null>(null)
const providerSingleCaseExecutorDrill = ref<SyntheticSingleCaseExecutorDrillResult | null>(null)
const providerNodeExecutionControlDrill = ref<SyntheticNodeExecutionControlDrillResult | null>(null)
const providerNodeTransactionDrill = ref<SyntheticNodeTransactionDrillResult | null>(null)
const providerSingleNodeCanaryPreview = ref<SingleNodeCanaryPreview | null>(null)
const providerSingleNodeCanaryExecutionPreview = ref<SingleNodeCanaryExecutionPreview | null>(null)
const providerSingleNodeCanaryConfirmed = ref(false)
const providerSingleCaseSixStepPreflight = ref<SingleCaseSixStepLivePreflight | null>(null)
const providerSingleCaseExecutionBootstrap = ref<SingleCaseExecutionBootstrapPreview | null>(null)
const providerSingleCaseExecutionBootstrapError = ref('')
const providerSingleCaseCheckpointHandoff = ref<SingleCaseCheckpointHandoffResult | null>(null)
const providerSingleCaseCheckpointHandoffConfirmed = ref(false)
const providerSingleCaseCheckpointHandoffError = ref('')
const providerSingleCaseNextNodePreview = ref<SingleCaseNextNodeExecutionPreview | null>(null)
const providerSingleCaseNextNodeResult = ref<SingleCaseNextNodeRunResult | null>(null)
const providerSingleCaseNextNodeConfirmed = ref(false)
const providerSingleCaseNextNodeError = ref('')
const providerSingleCaseMatchNodePreview = ref<SingleCaseMatchNodeExecutionPreview | null>(null)
const providerSingleCaseMatchNodeResult = ref<SingleCaseMatchNodeRunResult | null>(null)
const providerSingleCaseMatchNodeConfirmed = ref(false)
const providerSingleCaseMatchNodeError = ref('')
const providerSingleCaseScoreNodePreview = ref<SingleCaseScoreNodeExecutionPreview | null>(null)
const providerSingleCaseScoreNodeResult = ref<SingleCaseScoreNodeRunResult | null>(null)
const providerSingleCaseScoreNodeConfirmed = ref(false)
const providerSingleCaseScoreNodeError = ref('')
const providerSingleCaseQuestionsNodePreflight = ref<SingleCaseQuestionsNodePreflight | null>(null)
const providerSingleCaseQuestionsNodeError = ref('')
const providerSingleCaseQuestionsNodeExecutionPreview = ref<SingleCaseQuestionsNodeExecutionPreview | null>(null)
const providerSingleCaseQuestionsNodeResult = ref<SingleCaseQuestionsNodeRunResult | null>(null)
const providerSingleCaseQuestionsNodeConfirmed = ref(false)
const providerSingleCaseQuestionsNodeExecutionError = ref('')
const providerSingleCaseFirstAnswerPreflight = ref<SingleCaseFirstAnswerPreflight | null>(null)
const providerSingleCaseFirstAnswerError = ref('')
const providerConfigChecks = ref({
  beijing: false,
  payAsYouGo: false,
  selfProvidedQwen: false,
  localCredentialStorage: false,
})
const providerConsentChecks = ref({
  syntheticOnly: false,
  dataCategories: false,
  trainingAndRetention: false,
  providerEndpointAndModel: false,
})
const pdfSettings = ref<PdfRenderSettings>({
  font_size_pt: 10.5,
  line_spacing: 1.45,
  margin_top_pt: 48,
  margin_right_pt: 48,
  margin_bottom_pt: 48,
  margin_left_pt: 48,
})

const stepLabels = [
  '提交材料',
  '确认岗位要求',
  '查看初始匹配',
  '交互式补证据',
  '确认优化方案',
  '最终输出',
]

const experienceOptions: Array<{ value: ExperienceLevel; label: string }> = [
  { value: 'did', label: '做过' },
  { value: 'did_similar', label: '做过类似的' },
  { value: 'learned_only', label: '只了解过' },
  { value: 'never_did', label: '完全没做过' },
]

const decisionOptions: Array<{ value: OptimizationDecisionKind; label: string }> = [
  { value: 'accepted', label: '接受' },
  { value: 'accepted_with_edit', label: '从安全候选文本中修改后接受' },
  { value: 'keep_original', label: '保留原文' },
  { value: 'rejected', label: '拒绝该动作' },
  { value: 'pending', label: '暂不决定' },
  { value: 'fact_inaccurate', label: '事实不准确' },
  { value: 'supplement_evidence', label: '需要继续补证据' },
]

const statusLabels: Record<MatchStatus, string> = {
  satisfied: '已满足',
  partial: '部分满足',
  clue: '仅有线索',
  no_evidence: '暂无证据',
  cannot_determine: '无法判断',
  not_evaluated: '未评估',
}

const activeStep = computed(() => {
  const stage = session.value?.stage
  if (stage === 'final_output' || stage === 'review' || stage === 'resume_generation') return 6
  if (stage === 'optimization_plan') return 5
  if (stage === 'clarification') return 4
  if (session.value?.initial_score) return 3
  if (session.value?.requirements) return 2
  return 1
})

const canSubmitMaterials = computed(
  () =>
    !busy.value &&
    syntheticAcknowledged.value &&
    jobDescription.value.trim().length >= 20 &&
    resumeText.value.trim().length >= 20,
)

const canSaveProviderConfiguration = computed(() => Boolean(
  !providerBusy.value
  && providerWorkspaceId.value.trim()
  && providerApiKey.value.trim()
  && Object.values(providerConfigChecks.value).every(Boolean),
))

const canGrantProviderConsent = computed(() => Boolean(
  !providerBusy.value
  && providerSetup.value?.configuration_complete
  && !providerSetup.value.consent_granted
  && Object.values(providerConsentChecks.value).every(Boolean),
))

const canRunProviderSmoke = computed(() => Boolean(
  !providerBusy.value
  && providerSetup.value?.live_smoke_available
  && providerSmokePreview.value
  && providerSmokeConfirmed.value,
))

const canRunExtractRequirementsEval = computed(() => Boolean(
  !providerBusy.value
  && providerSetup.value?.live_extract_requirements_eval_available
  && providerEvalPreview.value
  && providerEvalConfirmed.value,
))

const canRunResumeEvidenceEval = computed(() => Boolean(
  !providerBusy.value
  && providerSetup.value?.live_resume_evidence_eval_available
  && providerEvidenceEvalPreview.value
  && providerEvidenceEvalConfirmed.value,
))

const canRunMatchRequirementsEval = computed(() => Boolean(
  !providerBusy.value
  && providerSetup.value?.live_match_requirements_eval_available
  && providerMatchEvalPreview.value
  && providerMatchEvalConfirmed.value,
))

const canRunClarificationQuestionsEval = computed(() => Boolean(
  !providerBusy.value
  && providerSetup.value?.live_clarification_questions_eval_available
  && providerClarificationEvalPreview.value
  && providerClarificationEvalConfirmed.value,
))

const canRunUserEvidenceEval = computed(() => Boolean(
  !providerBusy.value
  && providerSetup.value?.user_evidence_eval_preview_available
  && providerUserEvidenceEvalPreview.value
  && providerUserEvidenceEvalConfirmed.value,
))

const canRunOptimizationPlanEval = computed(() => Boolean(
  !providerBusy.value
  && providerSetup.value?.optimization_plan_eval_preview_available
  && providerOptimizationPlanEvalPreview.value
  && providerOptimizationPlanEvalConfirmed.value,
))

const canRunTargetedResumeEval = computed(() => Boolean(
  !providerBusy.value
  && providerSetup.value?.targeted_resume_eval_preview_available
  && providerTargetedResumeEvalPreview.value
  && providerTargetedResumeEvalConfirmed.value,
))

const canRunReviewerEval = computed(() => Boolean(
  !providerBusy.value
  && providerSetup.value?.reviewer_eval_preview_available
  && providerReviewerEvalPreview.value?.execution_enabled
  && providerReviewerEvalConfirmed.value,
))

const canSaveProject = computed(() => {
  const current = session.value
  if (!current?.materials || busy.value || !recoveryLimitAcknowledged.value) return false
  if (!currentSavedProject.value) return true
  return currentSavedProject.value.state_version !== current.state_version
})

const matchRows = computed(() => {
  const current = session.value
  if (!current?.requirements) return []
  return current.requirements.requirements.map(requirement => {
    const match = current.matches?.matches.find(
      item => item.requirement_id === requirement.requirement_id,
    )
    const evidence = match?.primary_evidence_id
      ? current.evidence?.evidences.find(
          item => item.evidence_id === match.primary_evidence_id,
        )
      : undefined
    const contribution = current.initial_score?.contributions.find(
      item => item.requirement_id === requirement.requirement_id,
    )
    return { requirement, match, evidence, contribution }
  })
})

function findActiveQuestionSet(current: AgentSession | null): ClarificationQuestionSet | null {
  const ledger = current?.clarification
  if (!ledger || ledger.completed) return null
  const summarizedRounds = new Set(ledger.round_summaries.map(item => item.round_number))
  return ledger.question_sets.find(item => !summarizedRounds.has(item.round_number)) ?? null
}

function findReopenedQuestion(current: AgentSession | null): ClarificationQuestion | null {
  const ledger = current?.clarification
  if (!ledger || ledger.completed) return null
  const latest = new Map(
    ledger.disposition_events.map(event => [event.question_id, event.kind]),
  )
  const reopenedQuestionId = [...latest.entries()]
    .find(([, kind]) => kind === 'reopened')?.[0]
  if (!reopenedQuestionId) return null
  return ledger.question_sets
    .flatMap(questionSet => questionSet.questions)
    .find(question => question.question_id === reopenedQuestionId) ?? null
}

const activeQuestionSet = computed(() => findActiveQuestionSet(session.value))
const reopenedQuestion = computed(() => findReopenedQuestion(session.value))

const reopenableSkippedQuestions = computed(() => {
  const ledger = session.value?.clarification
  if (!ledger?.completed) return []
  const latest = new Map(
    ledger.disposition_events.map(event => [event.question_id, event.kind]),
  )
  return ledger.question_sets
    .flatMap(questionSet => questionSet.questions)
    .filter(question => latest.get(question.question_id) === 'skipped')
})

const canSubmitClarification = computed(() => {
  const questionSet = activeQuestionSet.value
  if (!questionSet || busy.value) return false
  return questionSet.questions.every(question => {
    if (skippedQuestionDrafts.value[question.question_id]) return true
    const draft = answerDrafts.value[question.question_id]
    return Boolean(draft?.experienceLevel && draft.rawText.trim())
  })
})

const canSubmitReopenedClarification = computed(() => {
  const question = reopenedQuestion.value
  if (!question || busy.value) return false
  const draft = answerDrafts.value[question.question_id]
  return Boolean(draft?.experienceLevel && draft.rawText.trim())
})

const currentDraft = computed(() => {
  const current = session.value
  if (!current?.current_resume_draft_id) return null
  return current.resume_drafts.find(
    draft => draft.draft_id === current.current_resume_draft_id,
  ) ?? null
})

const latestReview = computed(() => session.value?.review_reports.at(-1) ?? null)
const currentDefensePack = computed(() => session.value?.defense_packs.at(-1) ?? null)
const hasClaimEdits = computed(() => {
  const draft = currentDraft.value
  return Boolean(draft?.claims.some(
    claim => (claimEditDrafts.value[claim.final_claim_id] ?? claim.final_text).trim() !== claim.final_text,
  ))
})
const canConfirmFinalText = computed(() => {
  const current = session.value
  const draft = currentDraft.value
  const review = latestReview.value
  const coverage = current?.coverage_score
  const pack = currentDefensePack.value
  return Boolean(
    current?.stage === 'review'
    && current.run_status === 'waiting_user'
    && draft
    && review?.final_output_eligible
    && review.draft_id === draft.draft_id
    && coverage?.draft_id === draft.draft_id
    && coverage.draft_version === draft.version
    && coverage.review_id === review.review_id
    && coverage.policy_version === current.score_policy_version
    && (
      !pack
      || (pack.draft_id === draft.draft_id && pack.approved_review_id === review.review_id)
    ),
  )
})
const canRetryDefensePack = computed(() => Boolean(
  canConfirmFinalText.value && !currentDefensePack.value,
))
const gapActions = computed(
  () => session.value?.optimization_plan?.actions.filter(action => action.change_type === 'gap_action') ?? [],
)

const canSaveDecisionChanges = computed(() => {
  const current = session.value
  const plan = current?.optimization_plan
  if (!current || !plan || busy.value) return false
  return plan.actions.some(action => {
    const draft = decisionDrafts.value[action.change_id]
    if (!draft?.kind || (draft.kind === 'accepted_with_edit' && !draft.editedText)) return false
    const previous = [...(current.optimization_decisions?.events ?? [])]
      .reverse()
      .find(event => event.change_id === action.change_id)
    const editedText = draft.kind === 'accepted_with_edit' ? draft.editedText : undefined
    return previous?.kind !== draft.kind || (previous.edited_text ?? undefined) !== editedText
  })
})

const canLockPlan = computed(() => {
  const current = session.value
  const plan = current?.optimization_plan
  const ledger = current?.optimization_decisions
  if (!plan || !ledger || ledger.locked || busy.value) return false
  const latest = new Map<string, OptimizationDecisionKind>()
  ledger.events.forEach(event => latest.set(event.change_id, event.kind))
  const blocking = new Set<OptimizationDecisionKind>([
    'pending',
    'fact_inaccurate',
    'supplement_evidence',
  ])
  return plan.actions.every(action => {
    const kind = latest.get(action.change_id)
    return Boolean(kind && !blocking.has(kind))
  })
})

function newAnswerDraft(): AnswerDraft {
  return {
    experienceLevel: '',
    rawText: '',
    task: '',
    actions: '',
    toolsOrMethods: '',
    challenge: '',
    result: '',
    decisions: '',
    collaborationBoundaries: '',
  }
}

function latestDecision(actionId: string): OptimizationDecisionKind | null {
  const events = session.value?.optimization_decisions?.events ?? []
  return [...events].reverse().find(event => event.change_id === actionId)?.kind ?? null
}

function syncInteractionDrafts(current: AgentSession): void {
  const questionSet = findActiveQuestionSet(current)
  questionSet?.questions.forEach(question => {
    if (!answerDrafts.value[question.question_id]) {
      answerDrafts.value[question.question_id] = newAnswerDraft()
    }
    if (skippedQuestionDrafts.value[question.question_id] === undefined) {
      skippedQuestionDrafts.value[question.question_id] = false
    }
  })
  const reopened = findReopenedQuestion(current)
  if (reopened && !answerDrafts.value[reopened.question_id]) {
    answerDrafts.value[reopened.question_id] = newAnswerDraft()
  }

  const events = current.optimization_decisions?.events ?? []
  const latest = new Map(events.map(event => [event.change_id, event]))
  current.optimization_plan?.actions.forEach(action => {
    const event = latest.get(action.change_id)
    if (event) {
      decisionDrafts.value[action.change_id] = {
        kind: event.kind,
        editedText: event.edited_text ?? '',
      }
    } else if (!decisionDrafts.value[action.change_id]) {
      decisionDrafts.value[action.change_id] = { kind: '', editedText: '' }
    }
  })

  const currentResumeDraft = current.resume_drafts.find(
    draft => draft.draft_id === current.current_resume_draft_id,
  )
  claimEditDrafts.value = Object.fromEntries(
    (currentResumeDraft?.claims ?? []).map(claim => [claim.final_claim_id, claim.final_text]),
  )
  finalTextConfirmed.value = false
  missingDefensePackAccepted.value = false
  unreviewedExportAcknowledged.value = false
}

function describeError(error: unknown): string {
  if (error instanceof AgentApiError) return `${error.message}（${error.code}）`
  if (error instanceof Error) return error.message
  return '发生了无法识别的错误。'
}

async function run(action: () => Promise<AgentSession>): Promise<void> {
  busy.value = true
  errorMessage.value = ''
  try {
    const next = await action()
    session.value = next
    syncInteractionDrafts(next)
  } catch (error) {
    errorMessage.value = describeError(error)
  } finally {
    busy.value = false
  }
}

async function initialize(): Promise<void> {
  busy.value = true
  errorMessage.value = ''
  try {
    await bootstrapAgent()
    const created = await createAgentSession()
    session.value = created
    syncInteractionDrafts(created)
    savedProjects.value = await listSavedProjects()
    try {
      providerSetup.value = await getBailianSetupStatus()
      providerWorkspaceId.value = providerSetup.value.workspace_id ?? ''
    } catch (error) {
      providerError.value = describeError(error)
    }
  } catch (error) {
    errorMessage.value = describeError(error)
  } finally {
    busy.value = false
  }
}

async function saveProviderConfiguration(): Promise<void> {
  if (!canSaveProviderConfiguration.value) return
  providerBusy.value = true
  providerError.value = ''
  providerSmokePreview.value = null
  providerSmokeConfirmed.value = false
  providerEvalPreview.value = null
  providerEvalConfirmed.value = false
  providerEvidenceEvalPreview.value = null
  providerEvidenceEvalConfirmed.value = false
  providerMatchEvalPreview.value = null
  providerMatchEvalConfirmed.value = false
  providerClarificationEvalPreview.value = null
  providerClarificationEvalConfirmed.value = false
  providerUserEvidenceEvalPreview.value = null
  providerUserEvidenceEvalConfirmed.value = false
  providerOptimizationPlanEvalPreview.value = null
  providerOptimizationPlanEvalConfirmed.value = false
  providerTargetedResumeEvalPreview.value = null
  providerTargetedResumeEvalConfirmed.value = false
  providerReviewerEvalPreview.value = null
  providerReviewerEvalConfirmed.value = false
  providerSixStepEvalContract.value = null
  providerSixStepExecutionEnvelope.value = null
  providerSixStepRecoveryDrill.value = null
  providerSingleCaseExecutorDrill.value = null
  providerNodeExecutionControlDrill.value = null
  providerNodeTransactionDrill.value = null
  providerSingleNodeCanaryPreview.value = null
  try {
    providerSetup.value = await configureBailianProvider({
      workspace_id: providerWorkspaceId.value.trim(),
      api_key: providerApiKey.value.trim(),
    })
    providerWorkspaceId.value = providerSetup.value.workspace_id ?? ''
    providerConfigChecks.value = {
      beijing: false,
      payAsYouGo: false,
      selfProvidedQwen: false,
      localCredentialStorage: false,
    }
    providerConsentChecks.value = {
      syntheticOnly: false,
      dataCategories: false,
      trainingAndRetention: false,
      providerEndpointAndModel: false,
    }
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerApiKey.value = ''
    providerBusy.value = false
  }
}

async function grantProviderConsent(): Promise<void> {
  if (!providerSetup.value || !canGrantProviderConsent.value) return
  providerBusy.value = true
  providerError.value = ''
  providerSmokePreview.value = null
  providerSmokeConfirmed.value = false
  providerEvalPreview.value = null
  providerEvalConfirmed.value = false
  providerEvidenceEvalPreview.value = null
  providerEvidenceEvalConfirmed.value = false
  providerMatchEvalPreview.value = null
  providerMatchEvalConfirmed.value = false
  providerClarificationEvalPreview.value = null
  providerClarificationEvalConfirmed.value = false
  providerUserEvidenceEvalPreview.value = null
  providerUserEvidenceEvalConfirmed.value = false
  providerOptimizationPlanEvalPreview.value = null
  providerOptimizationPlanEvalConfirmed.value = false
  providerTargetedResumeEvalPreview.value = null
  providerTargetedResumeEvalConfirmed.value = false
  providerReviewerEvalPreview.value = null
  providerReviewerEvalConfirmed.value = false
  providerSixStepEvalContract.value = null
  providerSixStepExecutionEnvelope.value = null
  providerSixStepRecoveryDrill.value = null
  providerSingleCaseExecutorDrill.value = null
  providerNodeExecutionControlDrill.value = null
  providerNodeTransactionDrill.value = null
  providerSingleNodeCanaryPreview.value = null
  try {
    providerSetup.value = await grantBailianSyntheticEvalConsent(providerSetup.value)
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function withdrawProviderConsent(): Promise<void> {
  if (!providerSetup.value?.consent_granted || providerBusy.value) return
  providerBusy.value = true
  providerError.value = ''
  providerSmokePreview.value = null
  providerSmokeConfirmed.value = false
  providerEvalPreview.value = null
  providerEvalConfirmed.value = false
  providerEvidenceEvalPreview.value = null
  providerEvidenceEvalConfirmed.value = false
  providerMatchEvalPreview.value = null
  providerMatchEvalConfirmed.value = false
  providerClarificationEvalPreview.value = null
  providerClarificationEvalConfirmed.value = false
  providerUserEvidenceEvalPreview.value = null
  providerUserEvidenceEvalConfirmed.value = false
  providerOptimizationPlanEvalPreview.value = null
  providerOptimizationPlanEvalConfirmed.value = false
  providerTargetedResumeEvalPreview.value = null
  providerTargetedResumeEvalConfirmed.value = false
  providerReviewerEvalPreview.value = null
  providerReviewerEvalConfirmed.value = false
  providerSixStepEvalContract.value = null
  providerSixStepExecutionEnvelope.value = null
  providerSixStepRecoveryDrill.value = null
  providerSingleCaseExecutorDrill.value = null
  providerNodeExecutionControlDrill.value = null
  providerNodeTransactionDrill.value = null
  providerSingleNodeCanaryPreview.value = null
  try {
    providerSetup.value = await revokeBailianConsent()
    providerConsentChecks.value = {
      syntheticOnly: false,
      dataCategories: false,
      trainingAndRetention: false,
      providerEndpointAndModel: false,
    }
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function removeProviderConfiguration(): Promise<void> {
  if (!providerSetup.value?.configuration_complete || providerBusy.value) return
  if (!window.confirm('确认删除本机保存的百炼 Workspace ID、API Key，并撤回当前云端授权？')) return
  providerBusy.value = true
  providerError.value = ''
  providerSmokePreview.value = null
  providerSmokeConfirmed.value = false
  providerEvalPreview.value = null
  providerEvalConfirmed.value = false
  providerEvidenceEvalPreview.value = null
  providerEvidenceEvalConfirmed.value = false
  providerMatchEvalPreview.value = null
  providerMatchEvalConfirmed.value = false
  providerClarificationEvalPreview.value = null
  providerClarificationEvalConfirmed.value = false
  providerUserEvidenceEvalPreview.value = null
  providerUserEvidenceEvalConfirmed.value = false
  providerOptimizationPlanEvalPreview.value = null
  providerOptimizationPlanEvalConfirmed.value = false
  providerTargetedResumeEvalPreview.value = null
  providerTargetedResumeEvalConfirmed.value = false
  providerReviewerEvalPreview.value = null
  providerReviewerEvalConfirmed.value = false
  providerSixStepEvalContract.value = null
  providerSixStepExecutionEnvelope.value = null
  providerSixStepRecoveryDrill.value = null
  providerSingleCaseExecutorDrill.value = null
  providerNodeExecutionControlDrill.value = null
  providerNodeTransactionDrill.value = null
  providerSingleNodeCanaryPreview.value = null
  try {
    providerSetup.value = await deleteBailianConfiguration()
    providerWorkspaceId.value = ''
    providerApiKey.value = ''
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function prepareProviderSmoke(): Promise<void> {
  if (!providerSetup.value?.live_smoke_available || providerBusy.value) return
  providerBusy.value = true
  providerError.value = ''
  providerSmokePreview.value = null
  providerSmokeConfirmed.value = false
  try {
    providerSmokePreview.value = await prepareBailianSyntheticSmoke()
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function executeProviderSmoke(): Promise<void> {
  const preview = providerSmokePreview.value
  if (!preview || !canRunProviderSmoke.value) return
  providerBusy.value = true
  providerError.value = ''
  try {
    await runBailianSyntheticSmoke(preview)
    providerSetup.value = await getBailianSetupStatus()
  } catch (error) {
    providerError.value = describeError(error)
    try {
      providerSetup.value = await getBailianSetupStatus()
    } catch {
      // Keep the original provider error visible.
    }
  } finally {
    providerSmokePreview.value = null
    providerSmokeConfirmed.value = false
    providerBusy.value = false
  }
}

async function prepareExtractRequirementsEval(): Promise<void> {
  if (
    !providerSetup.value?.live_extract_requirements_eval_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerEvalPreview.value = null
  providerEvalConfirmed.value = false
  try {
    providerEvalPreview.value = await prepareExtractRequirementsEvalWave()
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function executeExtractRequirementsEval(): Promise<void> {
  const preview = providerEvalPreview.value
  if (!preview || !canRunExtractRequirementsEval.value) return
  providerBusy.value = true
  providerError.value = ''
  try {
    await runExtractRequirementsEvalWave(preview)
    providerSetup.value = await getBailianSetupStatus()
  } catch (error) {
    providerError.value = describeError(error)
    try {
      providerSetup.value = await getBailianSetupStatus()
    } catch {
      // Keep the original Eval execution error visible.
    }
  } finally {
    providerEvalPreview.value = null
    providerEvalConfirmed.value = false
    providerBusy.value = false
  }
}

async function prepareResumeEvidenceEval(): Promise<void> {
  if (
    !providerSetup.value?.live_resume_evidence_eval_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerEvidenceEvalPreview.value = null
  providerEvidenceEvalConfirmed.value = false
  try {
    providerEvidenceEvalPreview.value = await prepareResumeEvidenceEvalWave()
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function executeResumeEvidenceEval(): Promise<void> {
  const preview = providerEvidenceEvalPreview.value
  if (!preview || !canRunResumeEvidenceEval.value) return
  providerBusy.value = true
  providerError.value = ''
  try {
    await runResumeEvidenceEvalWave(preview)
    providerSetup.value = await getBailianSetupStatus()
  } catch (error) {
    providerError.value = describeError(error)
    try {
      providerSetup.value = await getBailianSetupStatus()
    } catch {
      // Keep the original Eval execution error visible.
    }
  } finally {
    providerEvidenceEvalPreview.value = null
    providerEvidenceEvalConfirmed.value = false
    providerBusy.value = false
  }
}

async function prepareMatchRequirementsEval(): Promise<void> {
  if (
    !providerSetup.value?.live_match_requirements_eval_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerMatchEvalPreview.value = null
  providerMatchEvalConfirmed.value = false
  try {
    providerMatchEvalPreview.value = await prepareMatchRequirementsEvalWave()
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function executeMatchRequirementsEval(): Promise<void> {
  const preview = providerMatchEvalPreview.value
  if (!preview || !canRunMatchRequirementsEval.value) return
  providerBusy.value = true
  providerError.value = ''
  try {
    await runMatchRequirementsEvalWave(preview)
    providerSetup.value = await getBailianSetupStatus()
  } catch (error) {
    providerError.value = describeError(error)
    try {
      providerSetup.value = await getBailianSetupStatus()
    } catch {
      // Keep the original Eval execution error visible.
    }
  } finally {
    providerMatchEvalPreview.value = null
    providerMatchEvalConfirmed.value = false
    providerBusy.value = false
  }
}

async function prepareClarificationQuestionsEval(): Promise<void> {
  if (
    !providerSetup.value?.live_clarification_questions_eval_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerClarificationEvalPreview.value = null
  providerClarificationEvalConfirmed.value = false
  try {
    providerClarificationEvalPreview.value = (
      await prepareClarificationQuestionsEvalWave()
    )
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function executeClarificationQuestionsEval(): Promise<void> {
  const preview = providerClarificationEvalPreview.value
  if (!preview || !canRunClarificationQuestionsEval.value) return
  providerBusy.value = true
  providerError.value = ''
  try {
    await runClarificationQuestionsEvalWave(preview)
    providerSetup.value = await getBailianSetupStatus()
  } catch (error) {
    providerError.value = describeError(error)
    try {
      providerSetup.value = await getBailianSetupStatus()
    } catch {
      // Keep the original Eval execution error visible.
    }
  } finally {
    providerClarificationEvalPreview.value = null
    providerClarificationEvalConfirmed.value = false
    providerBusy.value = false
  }
}

async function prepareUserEvidenceEval(): Promise<void> {
  if (
    !providerSetup.value?.user_evidence_eval_preview_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerUserEvidenceEvalPreview.value = null
  providerUserEvidenceEvalConfirmed.value = false
  try {
    providerUserEvidenceEvalPreview.value = (
      await prepareUserEvidenceEvalWave()
    )
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function executeUserEvidenceEval(): Promise<void> {
  const preview = providerUserEvidenceEvalPreview.value
  if (!preview || !canRunUserEvidenceEval.value) return
  providerBusy.value = true
  providerError.value = ''
  try {
    await runUserEvidenceEvalWave(preview)
    providerSetup.value = await getBailianSetupStatus()
  } catch (error) {
    providerError.value = describeError(error)
    try {
      providerSetup.value = await getBailianSetupStatus()
    } catch {
      // Keep the original Eval execution error visible.
    }
  } finally {
    providerUserEvidenceEvalPreview.value = null
    providerUserEvidenceEvalConfirmed.value = false
    providerBusy.value = false
  }
}

async function prepareOptimizationPlanEval(): Promise<void> {
  if (
    !providerSetup.value?.optimization_plan_eval_preview_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerOptimizationPlanEvalPreview.value = null
  providerOptimizationPlanEvalConfirmed.value = false
  try {
    providerOptimizationPlanEvalPreview.value = (
      await prepareOptimizationPlanEvalPreview()
    )
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function executeOptimizationPlanEval(): Promise<void> {
  const preview = providerOptimizationPlanEvalPreview.value
  if (!preview || !canRunOptimizationPlanEval.value) return
  providerBusy.value = true
  providerError.value = ''
  try {
    await runOptimizationPlanEvalWave(preview)
    providerSetup.value = await getBailianSetupStatus()
  } catch (error) {
    providerError.value = describeError(error)
    try {
      providerSetup.value = await getBailianSetupStatus()
    } catch {
      // Keep the original Eval execution error visible.
    }
  } finally {
    providerOptimizationPlanEvalPreview.value = null
    providerOptimizationPlanEvalConfirmed.value = false
    providerBusy.value = false
  }
}

async function prepareTargetedResumeEval(): Promise<void> {
  if (
    !providerSetup.value?.targeted_resume_eval_preview_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerTargetedResumeEvalPreview.value = null
  providerTargetedResumeEvalConfirmed.value = false
  try {
    providerTargetedResumeEvalPreview.value = (
      await prepareTargetedResumeEvalPreview()
    )
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function executeTargetedResumeEval(): Promise<void> {
  const preview = providerTargetedResumeEvalPreview.value
  if (!preview || !canRunTargetedResumeEval.value) return
  providerBusy.value = true
  providerError.value = ''
  try {
    await runTargetedResumeEvalWave(preview)
    providerSetup.value = await getBailianSetupStatus()
  } catch (error) {
    providerError.value = describeError(error)
    try {
      providerSetup.value = await getBailianSetupStatus()
    } catch {
      // Keep the original Eval execution error visible.
    }
  } finally {
    providerTargetedResumeEvalPreview.value = null
    providerTargetedResumeEvalConfirmed.value = false
    providerBusy.value = false
  }
}

async function prepareReviewerEval(): Promise<void> {
  if (
    !providerSetup.value?.reviewer_eval_preview_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerReviewerEvalPreview.value = null
  providerReviewerEvalConfirmed.value = false
  try {
    providerReviewerEvalPreview.value = (
      await prepareReviewerEvalPreview()
    )
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function executeReviewerEval(): Promise<void> {
  const preview = providerReviewerEvalPreview.value
  if (!preview || !canRunReviewerEval.value) return
  providerBusy.value = true
  providerError.value = ''
  try {
    await runReviewerEvalWave(preview)
    providerSetup.value = await getBailianSetupStatus()
  } catch (error) {
    providerError.value = describeError(error)
    try {
      providerSetup.value = await getBailianSetupStatus()
    } catch {
      // Keep the original Eval execution error visible.
    }
  } finally {
    providerReviewerEvalPreview.value = null
    providerReviewerEvalConfirmed.value = false
    providerBusy.value = false
  }
}

async function prepareSixStepEvalContract(): Promise<void> {
  if (
    !providerSetup.value?.six_step_eval_contract_preview_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSixStepEvalContract.value = null
  providerSixStepExecutionEnvelope.value = null
  providerSixStepRecoveryDrill.value = null
  providerSingleCaseExecutorDrill.value = null
  providerNodeExecutionControlDrill.value = null
  providerNodeTransactionDrill.value = null
  providerSingleNodeCanaryPreview.value = null
  try {
    providerSixStepEvalContract.value = (
      await prepareSyntheticSixStepEvalContract()
    )
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function prepareSixStepExecutionEnvelope(): Promise<void> {
  if (
    !providerSetup.value?.six_step_execution_envelope_preview_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSixStepExecutionEnvelope.value = null
  providerSixStepRecoveryDrill.value = null
  providerSingleCaseExecutorDrill.value = null
  providerNodeExecutionControlDrill.value = null
  providerNodeTransactionDrill.value = null
  providerSingleNodeCanaryPreview.value = null
  try {
    providerSixStepExecutionEnvelope.value = (
      await prepareSyntheticSixStepExecutionEnvelope()
    )
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function runSixStepRecoveryDrill(): Promise<void> {
  if (
    !providerSetup.value?.six_step_recovery_drill_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSixStepRecoveryDrill.value = null
  providerSingleCaseExecutorDrill.value = null
  providerNodeExecutionControlDrill.value = null
  providerNodeTransactionDrill.value = null
  providerSingleNodeCanaryPreview.value = null
  try {
    providerSixStepRecoveryDrill.value = (
      await runSyntheticSixStepRecoveryDrill()
    )
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function runSingleCaseExecutorDrill(): Promise<void> {
  if (
    !providerSetup.value?.six_step_single_case_executor_drill_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleCaseExecutorDrill.value = null
  providerNodeExecutionControlDrill.value = null
  providerNodeTransactionDrill.value = null
  providerSingleNodeCanaryPreview.value = null
  try {
    providerSingleCaseExecutorDrill.value = (
      await runSyntheticSingleCaseExecutorDrill()
    )
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function runNodeExecutionControlDrill(): Promise<void> {
  if (
    !providerSetup.value?.six_step_node_execution_control_drill_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerNodeExecutionControlDrill.value = null
  providerNodeTransactionDrill.value = null
  providerSingleNodeCanaryPreview.value = null
  try {
    providerNodeExecutionControlDrill.value = (
      await runSyntheticNodeExecutionControlDrill()
    )
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function runNodeTransactionDrill(): Promise<void> {
  if (
    !providerSetup.value?.six_step_node_transaction_drill_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerNodeTransactionDrill.value = null
  providerSingleNodeCanaryPreview.value = null
  try {
    providerNodeTransactionDrill.value = (
      await runSyntheticNodeTransactionDrill()
    )
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function prepareSingleNodeCanary(): Promise<void> {
  if (
    !providerSetup.value?.six_step_single_node_canary_preview_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleNodeCanaryPreview.value = null
  try {
    providerSingleNodeCanaryPreview.value = (
      await prepareSingleNodeCanaryPreview()
    )
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function prepareSingleNodeCanaryExecutionConfirmation(): Promise<void> {
  if (
    !providerSetup.value?.single_node_canary_execution_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleNodeCanaryExecutionPreview.value = null
  providerSingleNodeCanaryConfirmed.value = false
  try {
    providerSingleNodeCanaryExecutionPreview.value = (
      await prepareSingleNodeCanaryExecution()
    )
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function executeSingleNodeCanary(): Promise<void> {
  const preview = providerSingleNodeCanaryExecutionPreview.value
  if (!preview || !providerSingleNodeCanaryConfirmed.value || providerBusy.value) return
  providerBusy.value = true
  providerError.value = ''
  try {
    await runSingleNodeCanary(preview)
    providerSetup.value = await getBailianSetupStatus()
    providerSingleNodeCanaryExecutionPreview.value = null
    providerSingleNodeCanaryConfirmed.value = false
  } catch (error) {
    providerError.value = describeError(error)
    providerSingleNodeCanaryExecutionPreview.value = null
    providerSingleNodeCanaryConfirmed.value = false
    providerSetup.value = await getBailianSetupStatus().catch(() => providerSetup.value)
  } finally {
    providerBusy.value = false
  }
}

async function prepareSingleCaseSixStepPreflight(): Promise<void> {
  if (
    !providerSetup.value?.single_case_six_step_preflight_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleCaseSixStepPreflight.value = null
  try {
    providerSingleCaseSixStepPreflight.value = (
      await prepareSingleCaseSixStepLivePreflight()
    )
  } catch (error) {
    providerError.value = describeError(error)
  } finally {
    providerBusy.value = false
  }
}

async function prepareSingleCaseExecutionBootstrap(): Promise<void> {
  if (
    !providerSetup.value?.single_case_execution_bootstrap_preview_available
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleCaseExecutionBootstrapError.value = ''
  providerSingleCaseExecutionBootstrap.value = null
  try {
    providerSingleCaseExecutionBootstrap.value = (
      await prepareSingleCaseExecutionBootstrapPreview()
    )
  } catch (error) {
    const message = describeError(error)
    providerError.value = message
    providerSingleCaseExecutionBootstrapError.value = message
  } finally {
    providerBusy.value = false
  }
}

async function commitSingleCaseCheckpointHandoffAction(): Promise<void> {
  const preview = providerSingleCaseExecutionBootstrap.value
  if (
    !preview
    || !providerSingleCaseCheckpointHandoffConfirmed.value
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleCaseCheckpointHandoffError.value = ''
  try {
    providerSingleCaseCheckpointHandoff.value = (
      await commitSingleCaseCheckpointHandoff(preview)
    )
    providerSingleCaseCheckpointHandoffConfirmed.value = false
  } catch (error) {
    const message = describeError(error)
    providerError.value = message
    providerSingleCaseCheckpointHandoffError.value = message
  } finally {
    providerBusy.value = false
  }
}

async function prepareSingleCaseNextNodeExecutionAction(): Promise<void> {
  if (
    !providerSingleCaseCheckpointHandoff.value
    || providerSingleCaseNextNodeResult.value
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleCaseNextNodeError.value = ''
  providerSingleCaseNextNodePreview.value = null
  providerSingleCaseNextNodeConfirmed.value = false
  try {
    providerSingleCaseNextNodePreview.value = (
      await prepareSingleCaseNextNodeExecution()
    )
  } catch (error) {
    const message = describeError(error)
    providerError.value = message
    providerSingleCaseNextNodeError.value = message
  } finally {
    providerBusy.value = false
  }
}

async function runSingleCaseNextNodeAction(): Promise<void> {
  const preview = providerSingleCaseNextNodePreview.value
  if (
    !preview
    || !providerSingleCaseNextNodeConfirmed.value
    || providerSingleCaseNextNodeResult.value
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleCaseNextNodeError.value = ''
  try {
    providerSingleCaseNextNodeResult.value = (
      await runSingleCaseNextNode(preview)
    )
    providerSingleCaseNextNodeConfirmed.value = false
  } catch (error) {
    const message = describeError(error)
    providerError.value = message
    providerSingleCaseNextNodeError.value = message
    providerSingleCaseNextNodePreview.value = null
    providerSingleCaseNextNodeConfirmed.value = false
  } finally {
    providerBusy.value = false
  }
}

async function prepareSingleCaseMatchNodeExecutionAction(): Promise<void> {
  if (
    !providerSingleCaseNextNodeResult.value
    || providerSingleCaseNextNodeResult.value.eval_gate !== 'pass'
    || providerSingleCaseMatchNodeResult.value
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleCaseMatchNodeError.value = ''
  providerSingleCaseMatchNodePreview.value = null
  providerSingleCaseMatchNodeConfirmed.value = false
  try {
    providerSingleCaseMatchNodePreview.value = (
      await prepareSingleCaseMatchNodeExecution()
    )
  } catch (error) {
    const message = describeError(error)
    providerError.value = message
    providerSingleCaseMatchNodeError.value = message
  } finally {
    providerBusy.value = false
  }
}

async function runSingleCaseMatchNodeAction(): Promise<void> {
  const preview = providerSingleCaseMatchNodePreview.value
  if (
    !preview
    || !providerSingleCaseMatchNodeConfirmed.value
    || providerSingleCaseMatchNodeResult.value
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleCaseMatchNodeError.value = ''
  try {
    providerSingleCaseMatchNodeResult.value = (
      await runSingleCaseMatchNode(preview)
    )
    providerSingleCaseMatchNodeConfirmed.value = false
  } catch (error) {
    const message = describeError(error)
    providerError.value = message
    providerSingleCaseMatchNodeError.value = message
    providerSingleCaseMatchNodePreview.value = null
    providerSingleCaseMatchNodeConfirmed.value = false
  } finally {
    providerBusy.value = false
  }
}

async function prepareSingleCaseScoreNodeExecutionAction(): Promise<void> {
  if (
    !providerSingleCaseMatchNodeResult.value
    || providerSingleCaseMatchNodeResult.value.eval_gate !== 'pass'
    || providerSingleCaseScoreNodeResult.value
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleCaseScoreNodeError.value = ''
  providerSingleCaseScoreNodePreview.value = null
  providerSingleCaseScoreNodeConfirmed.value = false
  try {
    providerSingleCaseScoreNodePreview.value = (
      await prepareSingleCaseScoreNodeExecution()
    )
  } catch (error) {
    const message = describeError(error)
    providerError.value = message
    providerSingleCaseScoreNodeError.value = message
  } finally {
    providerBusy.value = false
  }
}

async function runSingleCaseScoreNodeAction(): Promise<void> {
  const preview = providerSingleCaseScoreNodePreview.value
  if (
    !preview
    || !providerSingleCaseScoreNodeConfirmed.value
    || providerSingleCaseScoreNodeResult.value
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleCaseScoreNodeError.value = ''
  try {
    providerSingleCaseScoreNodeResult.value = (
      await runSingleCaseScoreNode(preview)
    )
    providerSingleCaseScoreNodeConfirmed.value = false
  } catch (error) {
    const message = describeError(error)
    providerError.value = message
    providerSingleCaseScoreNodeError.value = message
    providerSingleCaseScoreNodePreview.value = null
    providerSingleCaseScoreNodeConfirmed.value = false
  } finally {
    providerBusy.value = false
  }
}

async function prepareSingleCaseQuestionsNodePreflightAction(): Promise<void> {
  if (
    !providerSingleCaseScoreNodeResult.value
    || providerSingleCaseScoreNodeResult.value.deterministic_gate !== 'pass'
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleCaseQuestionsNodeError.value = ''
  providerSingleCaseQuestionsNodePreflight.value = null
  try {
    providerSingleCaseQuestionsNodePreflight.value = (
      await prepareSingleCaseQuestionsNodePreflight()
    )
  } catch (error) {
    const message = describeError(error)
    providerError.value = message
    providerSingleCaseQuestionsNodeError.value = message
  } finally {
    providerBusy.value = false
  }
}

async function prepareSingleCaseQuestionsNodeExecutionAction(): Promise<void> {
  if (!providerSingleCaseQuestionsNodePreflight.value || providerBusy.value) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleCaseQuestionsNodeExecutionError.value = ''
  providerSingleCaseQuestionsNodeExecutionPreview.value = null
  providerSingleCaseQuestionsNodeConfirmed.value = false
  try {
    providerSingleCaseQuestionsNodeExecutionPreview.value = (
      await prepareSingleCaseQuestionsNodeExecution()
    )
  } catch (error) {
    const message = describeError(error)
    providerError.value = message
    providerSingleCaseQuestionsNodeExecutionError.value = message
  } finally {
    providerBusy.value = false
  }
}

async function runSingleCaseQuestionsNodeAction(): Promise<void> {
  const preview = providerSingleCaseQuestionsNodeExecutionPreview.value
  if (!preview || !providerSingleCaseQuestionsNodeConfirmed.value || providerSingleCaseQuestionsNodeResult.value || providerBusy.value) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleCaseQuestionsNodeExecutionError.value = ''
  try {
    const result = await runSingleCaseQuestionsNode(preview)
    providerSingleCaseQuestionsNodeConfirmed.value = false
    providerSetup.value = await getBailianSetupStatus()
    providerSingleCaseQuestionsNodeResult.value = result
  } catch (error) {
    const message = describeError(error)
    providerError.value = message
    providerSingleCaseQuestionsNodeExecutionError.value = message
    providerSingleCaseQuestionsNodeExecutionPreview.value = null
    providerSingleCaseQuestionsNodeConfirmed.value = false
  } finally {
    providerBusy.value = false
  }
}

async function prepareSingleCaseFirstAnswerPreflightAction(): Promise<void> {
  if (
    !providerSingleCaseQuestionsNodeResult.value
    || providerSingleCaseQuestionsNodeResult.value.eval_gate !== 'pass'
    || providerBusy.value
  ) return
  providerBusy.value = true
  providerError.value = ''
  providerSingleCaseFirstAnswerError.value = ''
  providerSingleCaseFirstAnswerPreflight.value = null
  try {
    providerSingleCaseFirstAnswerPreflight.value = (
      await prepareSingleCaseFirstAnswerPreflight()
    )
  } catch (error) {
    const message = describeError(error)
    providerError.value = message
    providerSingleCaseFirstAnswerError.value = message
  } finally {
    providerBusy.value = false
  }
}

function adoptSession(next: AgentSession): void {
  session.value = next
  answerDrafts.value = {}
  skippedQuestionDrafts.value = {}
  decisionDrafts.value = {}
  syncInteractionDrafts(next)
  jobDescription.value = next.materials?.job_description ?? SYNTHETIC_JOB
  resumeText.value = next.materials?.resume_text ?? SYNTHETIC_RESUME
  jobFilePreview.value = null
  resumeFilePreview.value = null
  syntheticAcknowledged.value = false
}

async function persistCurrentProject(): Promise<void> {
  if (!session.value || !canSaveProject.value) return
  busy.value = true
  errorMessage.value = ''
  try {
    const saved = await saveAgentProject(session.value, currentSavedProject.value)
    currentSavedProject.value = saved
    savedProjects.value = await listSavedProjects()
  } catch (error) {
    errorMessage.value = describeError(error)
  } finally {
    busy.value = false
  }
}

async function restoreSavedProject(project: SavedProjectSummary): Promise<void> {
  if (busy.value || project.key_status !== 'available') return
  if (session.value?.session_id === project.source_session_id) {
    currentSavedProject.value = project
    return
  }
  busy.value = true
  errorMessage.value = ''
  try {
    try {
      const loaded = await getAgentSession(project.source_session_id)
      currentSavedProject.value = project
      adoptSession(loaded)
      return
    } catch (error) {
      if (!(error instanceof AgentApiError) || error.code !== 'session_not_found') throw error
    }
    const restored = await openSavedProject(project)
    currentSavedProject.value = restored.project
    adoptSession(restored.session)
  } catch (error) {
    errorMessage.value = describeError(error)
  } finally {
    busy.value = false
  }
}

async function removeSavedProject(project: SavedProjectSummary): Promise<void> {
  if (busy.value) return
  const confirmed = window.confirm(
    '确认删除这个本地项目？应用会销毁项目密钥并清除数据库记录；已手动导出的文件和系统备份不在删除范围内。',
  )
  if (!confirmed) return
  busy.value = true
  errorMessage.value = ''
  try {
    await deleteSavedProject(project)
    savedProjects.value = savedProjects.value.filter(item => item.project_id !== project.project_id)
    if (session.value?.session_id === project.source_session_id) {
      const created = await createAgentSession()
      currentSavedProject.value = null
      recoveryLimitAcknowledged.value = false
      adoptSession(created)
    }
  } catch (error) {
    errorMessage.value = describeError(error)
  } finally {
    busy.value = false
  }
}

async function submitMaterials(): Promise<void> {
  if (!session.value || !canSubmitMaterials.value) return
  const sessionId = session.value.session_id
  answerDrafts.value = {}
  decisionDrafts.value = {}
  await run(() => submitSyntheticMaterials(sessionId, jobDescription.value, resumeText.value))
  syntheticAcknowledged.value = false
}

async function parseMaterialFile(event: Event, target: MaterialTarget): Promise<void> {
  const input = event.currentTarget as HTMLInputElement
  const file = input.files?.[0]
  input.value = ''
  if (!file || !session.value || !syntheticAcknowledged.value) return
  busy.value = true
  errorMessage.value = ''
  try {
    const preview = await parseSyntheticAgentFile(session.value.session_id, file)
    if (target === 'job') jobFilePreview.value = preview
    else resumeFilePreview.value = preview
  } catch (error) {
    errorMessage.value = describeError(error)
  } finally {
    busy.value = false
  }
}

async function confirmParsedFile(target: MaterialTarget): Promise<void> {
  const current = session.value
  const preview = target === 'job' ? jobFilePreview.value : resumeFilePreview.value
  if (!current || !preview || preview.confirmed) return
  busy.value = true
  errorMessage.value = ''
  try {
    const confirmed = await confirmAgentFile(current.session_id, preview)
    if (target === 'job') {
      jobFilePreview.value = confirmed
      jobDescription.value = confirmed.full_text
    } else {
      resumeFilePreview.value = confirmed
      resumeText.value = confirmed.full_text
    }
  } catch (error) {
    errorMessage.value = describeError(error)
  } finally {
    busy.value = false
  }
}

async function confirmRequirements(): Promise<void> {
  if (!session.value) return
  await run(() => confirmAllRequirements(session.value as AgentSession))
}

async function beginClarification(): Promise<void> {
  if (!session.value) return
  await run(() => startClarification(session.value!.session_id))
}

function clarificationAnswerPayload(questionId: string): ClarificationAnswerPayload {
  const draft = answerDrafts.value[questionId] ?? newAnswerDraft()
  return {
    question_id: questionId,
    experience_level: draft.experienceLevel as ExperienceLevel,
    raw_text: draft.rawText.trim(),
    details: {
      task: draft.task.trim(),
      actions: draft.actions.trim(),
      tools_or_methods: draft.toolsOrMethods.trim(),
      challenge: draft.challenge.trim(),
      result: draft.result.trim(),
      decisions: draft.decisions.trim(),
      collaboration_boundaries: draft.collaborationBoundaries.trim(),
    },
  }
}

async function submitCurrentClarificationRound(): Promise<void> {
  const current = session.value
  const questionSet = activeQuestionSet.value
  if (!current || !questionSet || !canSubmitClarification.value) return
  await run(() => submitClarificationRound(
    current.session_id,
    questionSet.version,
    questionSet.questions
      .filter(question => !skippedQuestionDrafts.value[question.question_id])
      .map(question => clarificationAnswerPayload(question.question_id)),
    questionSet.questions
      .filter(question => skippedQuestionDrafts.value[question.question_id])
      .map(question => question.question_id),
  ))
}

async function reopenSkippedQuestion(questionId: string): Promise<void> {
  const current = session.value
  if (!current) return
  await run(() => reopenClarificationQuestion(
    current.session_id,
    current.state_version,
    questionId,
  ))
}

async function submitReopenedAnswer(): Promise<void> {
  const current = session.value
  const question = reopenedQuestion.value
  if (!current || !question || !canSubmitReopenedClarification.value) return
  await run(() => submitReopenedClarificationAnswer(
    current.session_id,
    current.state_version,
    clarificationAnswerPayload(question.question_id),
  ))
}

async function createOptimizationPlan(): Promise<void> {
  if (!session.value) return
  await run(() => generateOptimizationPlan(session.value!.session_id))
}

function acceptBatchEligible(): void {
  session.value?.optimization_plan?.actions.forEach(action => {
    if (action.confirmation_mode === 'batch_eligible') {
      decisionDrafts.value[action.change_id] = { kind: 'accepted', editedText: '' }
    }
  })
}

function safeEditChoices(action: OptimizationPlanAction): string[] {
  return [...new Set([action.original_text, action.proposed_text].filter(Boolean))] as string[]
}

async function saveOptimizationDecisions(): Promise<void> {
  const current = session.value
  const plan = current?.optimization_plan
  if (!current || !plan) return
  const decisions = plan.actions.flatMap(action => {
    const draft = decisionDrafts.value[action.change_id]
    if (!draft?.kind) return []
    const previous = [...(current.optimization_decisions?.events ?? [])]
      .reverse()
      .find(event => event.change_id === action.change_id)
    const editedText = draft.kind === 'accepted_with_edit' ? draft.editedText : undefined
    if (previous?.kind === draft.kind && (previous.edited_text ?? undefined) === editedText) return []
    return [{ change_id: action.change_id, kind: draft.kind, edited_text: editedText }]
  })
  if (!decisions.length) return
  await run(() => submitOptimizationDecisions(current.session_id, plan.version, decisions))
}

async function lockPlan(): Promise<void> {
  const current = session.value
  const plan = current?.optimization_plan
  if (!current || !plan || !canLockPlan.value) return
  await run(() => lockOptimizationPlan(current.session_id, plan.version))
}

async function generateResume(): Promise<void> {
  if (!session.value) return
  await run(() => generateTargetedResume(session.value!.session_id))
}

async function saveManualResumeEdits(): Promise<void> {
  const current = session.value
  const draft = currentDraft.value
  if (!current || !draft || !hasClaimEdits.value) return
  const edits = draft.claims
    .filter(claim => (claimEditDrafts.value[claim.final_claim_id] ?? claim.final_text).trim() !== claim.final_text)
    .map(claim => ({
      final_claim_id: claim.final_claim_id,
      edited_text: (claimEditDrafts.value[claim.final_claim_id] ?? claim.final_text).trim(),
    }))
  await run(() => editResumeDraft(current, edits))
}

async function reviewResume(): Promise<void> {
  if (!session.value) return
  await run(() => runResumeReview(session.value!.session_id))
}

async function approveFinalText(): Promise<void> {
  const withoutDefensePack = !currentDefensePack.value
  if (
    !session.value
    || !finalTextConfirmed.value
    || !canConfirmFinalText.value
    || (withoutDefensePack && !missingDefensePackAccepted.value)
  ) return
  await run(() => confirmFinalText(session.value!, withoutDefensePack))
}

async function retryCurrentDefensePack(): Promise<void> {
  if (!session.value || !canRetryDefensePack.value) return
  await run(() => retryDefensePack(session.value!.session_id))
}

async function downloadResumePdf(mode: 'formal' | 'unreviewed'): Promise<void> {
  if (!session.value) return
  busy.value = true
  errorMessage.value = ''
  try {
    const result = await exportResumePdf(session.value, mode, pdfSettings.value)
    const objectUrl = URL.createObjectURL(result.blob)
    const link = document.createElement('a')
    link.href = objectUrl
    link.download = result.filename
    link.click()
    URL.revokeObjectURL(objectUrl)
    const refreshed = await getAgentSession(session.value.session_id)
    session.value = refreshed
    syncInteractionDrafts(refreshed)
  } catch (error) {
    errorMessage.value = describeError(error)
  } finally {
    busy.value = false
  }
}

function matchStatusLabel(status: MatchStatus | undefined): string {
  return status ? statusLabels[status] : '未生成'
}

function formatTime(value: string): string {
  return new Date(value).toLocaleTimeString('zh-CN', { hour12: false })
}

function formatDateTime(value: string): string {
  return new Date(value).toLocaleString('zh-CN', { hour12: false })
}

function percent(value: number | undefined): string {
  return value === undefined ? '—' : `${Math.round(value * 100)}%`
}

function coverageComponentLabel(component: string): string {
  return {
    core_coverage: '核心要求覆盖',
    weighted_visibility: '高权重可见性',
    specificity_density: '具体性与信息密度',
    truthfulness_traceability: '真实性与可追溯',
  }[component] ?? component
}

function certificationStatusLabel(record: ToolCertificationRecord): string {
  return {
    passed: '已认证',
    missing: '缺少当前绑定结果',
    failed: 'Eval 未通过',
    version_mismatch: '工具或版本不匹配',
    model_mismatch: '模型快照不匹配',
    a_class_failure: '真实性底线失败',
    ledger_untrusted: '持久账本证据不可用',
  }[record.certification_status]
}

function systemBlockerLabel(code: string): string {
  return {
    nine_tool_component_certification_incomplete: '九工具组件认证尚未全部通过',
    synthetic_six_step_live_model_eval_not_completed: '尚未完成真实模型驱动的合成六步端到端 Eval',
    locked_eval_set_not_executed: '锁定集尚未执行',
    human_blind_review_not_completed: '人工盲评尚未完成',
    real_material_policy_gate_closed: '真实材料政策门仍关闭',
  }[code] ?? code
}

watch(jobDescription, value => {
  syntheticAcknowledged.value = false
  if (jobFilePreview.value && value !== jobFilePreview.value.full_text) {
    jobFilePreview.value = null
  }
})

watch(resumeText, value => {
  syntheticAcknowledged.value = false
  if (resumeFilePreview.value && value !== resumeFilePreview.value.full_text) {
    resumeFilePreview.value = null
  }
})

watch(providerSingleNodeCanaryPreview, () => {
  providerSingleNodeCanaryExecutionPreview.value = null
  providerSingleNodeCanaryConfirmed.value = false
})

watch(providerSingleCaseExecutionBootstrap, () => {
  providerSingleCaseCheckpointHandoff.value = null
  providerSingleCaseCheckpointHandoffConfirmed.value = false
  providerSingleCaseCheckpointHandoffError.value = ''
  providerSingleCaseNextNodePreview.value = null
  providerSingleCaseNextNodeResult.value = null
  providerSingleCaseNextNodeConfirmed.value = false
  providerSingleCaseNextNodeError.value = ''
  providerSingleCaseMatchNodePreview.value = null
  providerSingleCaseMatchNodeResult.value = null
  providerSingleCaseMatchNodeConfirmed.value = false
  providerSingleCaseMatchNodeError.value = ''
  providerSingleCaseScoreNodePreview.value = null
  providerSingleCaseScoreNodeResult.value = null
  providerSingleCaseScoreNodeConfirmed.value = false
  providerSingleCaseScoreNodeError.value = ''
  providerSingleCaseQuestionsNodePreflight.value = null
  providerSingleCaseQuestionsNodeError.value = ''
  providerSingleCaseQuestionsNodeExecutionPreview.value = null
  providerSingleCaseQuestionsNodeResult.value = null
  providerSingleCaseQuestionsNodeConfirmed.value = false
  providerSingleCaseQuestionsNodeExecutionError.value = ''
  providerSingleCaseFirstAnswerPreflight.value = null
  providerSingleCaseFirstAnswerError.value = ''
})

watch(providerSingleCaseCheckpointHandoff, () => {
  providerSingleCaseNextNodePreview.value = null
  providerSingleCaseNextNodeResult.value = null
  providerSingleCaseNextNodeConfirmed.value = false
  providerSingleCaseNextNodeError.value = ''
  providerSingleCaseMatchNodePreview.value = null
  providerSingleCaseMatchNodeResult.value = null
  providerSingleCaseMatchNodeConfirmed.value = false
  providerSingleCaseMatchNodeError.value = ''
  providerSingleCaseScoreNodePreview.value = null
  providerSingleCaseScoreNodeResult.value = null
  providerSingleCaseScoreNodeConfirmed.value = false
  providerSingleCaseScoreNodeError.value = ''
  providerSingleCaseQuestionsNodePreflight.value = null
  providerSingleCaseQuestionsNodeError.value = ''
  providerSingleCaseQuestionsNodeExecutionPreview.value = null
  providerSingleCaseQuestionsNodeResult.value = null
  providerSingleCaseQuestionsNodeConfirmed.value = false
  providerSingleCaseQuestionsNodeExecutionError.value = ''
  providerSingleCaseFirstAnswerPreflight.value = null
  providerSingleCaseFirstAnswerError.value = ''
})

watch(providerSingleCaseQuestionsNodePreflight, () => {
  providerSingleCaseQuestionsNodeExecutionPreview.value = null
  providerSingleCaseQuestionsNodeConfirmed.value = false
  providerSingleCaseQuestionsNodeExecutionError.value = ''
})

watch(providerSingleCaseQuestionsNodeResult, () => {
  providerSingleCaseFirstAnswerPreflight.value = null
  providerSingleCaseFirstAnswerError.value = ''
})

watch(providerSetup, value => {
  providerSingleCaseSixStepPreflight.value = null
  providerSingleCaseExecutionBootstrap.value = null
  providerSingleCaseExecutionBootstrapError.value = ''
  providerSingleCaseCheckpointHandoff.value = null
  providerSingleCaseCheckpointHandoffConfirmed.value = false
  providerSingleCaseCheckpointHandoffError.value = ''
  providerSingleCaseNextNodePreview.value = null
  providerSingleCaseNextNodeResult.value = (
    value?.last_single_case_next_node_result ?? null
  )
  providerSingleCaseNextNodeConfirmed.value = false
  providerSingleCaseNextNodeError.value = ''
  providerSingleCaseMatchNodePreview.value = null
  providerSingleCaseMatchNodeResult.value = (
    value?.last_single_case_match_node_result ?? null
  )
  providerSingleCaseMatchNodeConfirmed.value = false
  providerSingleCaseMatchNodeError.value = ''
  providerSingleCaseScoreNodePreview.value = null
  providerSingleCaseScoreNodeResult.value = (
    value?.last_single_case_score_node_result ?? null
  )
  providerSingleCaseScoreNodeConfirmed.value = false
  providerSingleCaseScoreNodeError.value = ''
  providerSingleCaseQuestionsNodePreflight.value = null
  providerSingleCaseQuestionsNodeError.value = ''
  providerSingleCaseQuestionsNodeExecutionPreview.value = null
  providerSingleCaseQuestionsNodeResult.value = (
    value?.last_single_case_questions_node_result ?? null
  )
  providerSingleCaseQuestionsNodeConfirmed.value = false
  providerSingleCaseQuestionsNodeExecutionError.value = ''
  providerSingleCaseFirstAnswerPreflight.value = null
  providerSingleCaseFirstAnswerError.value = ''
})

onMounted(initialize)
</script>

<template>
  <main class="agent-page">
    <header class="agent-header">
      <router-link to="/demo" class="back-link">← 返回安全演示</router-link>
      <div>
        <span class="eyebrow">Engineering Preview · 合成数据演示</span>
        <h1>可信 JD 定制简历 Agent</h1>
        <p>九工具组件已认证；单案例可信执行链完成前 5 个节点。真实材料和正式业务运行仍保持关闭。</p>
      </div>
      <div v-if="session" class="session-state">
        <span>阶段：{{ session.stage }}</span>
        <span>状态：{{ session.run_status }}</span>
        <span>版本：v{{ session.state_version }}</span>
      </div>
    </header>

    <section class="safety-notice">
      <strong>学习演示边界：</strong>
      请勿粘贴真实姓名、电话、邮箱、公司内部信息或真实个人简历。当前仍只验收 Agent 机制。
    </section>

    <section class="provider-setup-panel">
      <div class="provider-setup-heading">
        <div>
          <span class="eyebrow">Provider 边界 · 授权与一次性验证</span>
          <h2>阿里云百炼配置、授权与一次性验证</h2>
          <p>配置、授权、零联网预检和最终调用彼此独立；任何一步都不允许真实简历。</p>
        </div>
        <span :class="['provider-status', { ready: providerSetup?.consent_granted }]">
          {{ providerSetup?.consent_granted ? '配置与授权已就绪' : providerSetup?.configuration_complete ? '已配置，未授权' : '尚未配置' }}
        </span>
      </div>

      <div v-if="providerError" class="provider-error" role="alert">{{ providerError }}</div>

      <template v-if="providerSetup">
        <div class="provider-facts">
          <div><span>提供方</span><strong>{{ providerSetup.provider_name }}</strong></div>
          <div><span>地域</span><strong>华北 2（北京）</strong></div>
          <div><span>固定模型</span><strong>{{ providerSetup.model_snapshot }}</strong></div>
          <div><span>真实材料</span><strong>硬关闭</strong></div>
        </div>

        <div v-if="providerSetup.configuration_complete" class="configured-provider">
          <p><strong>Workspace：</strong>{{ providerSetup.workspace_id }}</p>
          <p><strong>固定端点：</strong><code>{{ providerSetup.endpoint }}</code></p>
          <p><strong>API Key：</strong>已保存在 Windows 凭据管理器；页面和 API 均不能读取原值。</p>
        </div>

        <details :open="!providerSetup.configuration_complete" class="provider-config-form">
          <summary>{{ providerSetup.configuration_complete ? '更换 Workspace 或 API Key' : '填写本地配置' }}</summary>
          <div class="provider-field-grid">
            <label><span>Workspace ID</span><input v-model="providerWorkspaceId" :disabled="providerBusy" autocomplete="off" placeholder="例如 llm-..." spellcheck="false"></label>
            <label><span>新版 Workspace API Key</span><input v-model="providerApiKey" type="password" :disabled="providerBusy" autocomplete="new-password" placeholder="sk-ws..." spellcheck="false"></label>
          </div>
          <label class="acknowledgement"><input v-model="providerConfigChecks.beijing" type="checkbox" :disabled="providerBusy">我确认选择的是华北 2（北京）地域，Workspace ID 将用于推导固定官方端点。</label>
          <label class="acknowledgement"><input v-model="providerConfigChecks.payAsYouGo" type="checkbox" :disabled="providerBusy">我确认使用按量付费 API，不是 Coding Plan、Token Plan 或共享中转服务。</label>
          <label class="acknowledgement"><input v-model="providerConfigChecks.selfProvidedQwen" type="checkbox" :disabled="providerBusy">我确认首轮只调用阿里云直接提供的千问固定快照，不使用百炼中的第三方模型。</label>
          <label class="acknowledgement"><input v-model="providerConfigChecks.localCredentialStorage" type="checkbox" :disabled="providerBusy">我同意将 API Key 仅保存到本机 Windows 凭据管理器；不会写入浏览器存储或项目数据库。</label>
          <button class="secondary-button" :disabled="!canSaveProviderConfiguration" @click="saveProviderConfiguration">保存或替换本地配置</button>
        </details>

        <div v-if="providerSetup.configuration_complete" class="provider-consent-box">
          <h3>本次授权披露</h3>
          <p><strong>用途：</strong>只允许 `model_eval_runner` 的合成数据模型评测。</p>
          <p><strong>数据类别：</strong>合成岗位/简历文本（按 job_sensitive 管理）与派生元数据。</p>
          <p><strong>训练与保留：</strong>{{ providerSetup.retention_rule }}</p>
          <p><strong>政策版本：</strong>{{ providerSetup.privacy_policy_version }}（复核 {{ providerSetup.reviewed_at }}）</p>
          <div class="policy-links"><a v-for="source in providerSetup.official_sources" :key="source.url" :href="source.url" target="_blank" rel="noreferrer">{{ source.title }}</a></div>

          <template v-if="!providerSetup.consent_granted">
            <label class="acknowledgement"><input v-model="providerConsentChecks.syntheticOnly" type="checkbox" :disabled="providerBusy">我确认首次联网只能使用应用内置的虚构合成案例，不包含我的真实简历。</label>
            <label class="acknowledgement"><input v-model="providerConsentChecks.dataCategories" type="checkbox" :disabled="providerBusy">我确认上述用途和数据类别，不授权凭据、直接身份信息或第三方受监管数据。</label>
            <label class="acknowledgement"><input v-model="providerConsentChecks.trainingAndRetention" type="checkbox" :disabled="providerBusy">我已阅读训练使用和最短必要保留说明。</label>
            <label class="acknowledgement"><input v-model="providerConsentChecks.providerEndpointAndModel" type="checkbox" :disabled="providerBusy">我确认本页显示的提供方、固定端点、固定模型和政策版本。</label>
            <button class="primary-button" :disabled="!canGrantProviderConsent" @click="grantProviderConsent">仅授予合成 Eval 权限</button>
          </template>
          <div v-else class="consent-granted">
            <p>已授权于 {{ formatDateTime(providerSetup.consent_granted_at as string) }}。授权不会触发联网；下方冒烟调用仍需两段式确认。</p>
            <button class="secondary-button" :disabled="providerBusy" @click="withdrawProviderConsent">撤回授权</button>
          </div>

          <div v-if="providerSetup.consent_granted" class="provider-smoke-box">
            <h3>一次性合成数据联网冒烟</h3>
            <p>第一步只生成费用、数据和版本预检，不联网。第二步才会向上方固定端点发送内置虚构案例，并产生一次按量调用。</p>

            <div v-if="providerSetup.last_smoke_result" :class="['smoke-result', providerSetup.last_smoke_result.status]">
              <strong>{{ providerSetup.last_smoke_result.status === 'succeeded' ? '最近一次验证成功' : '最近一次验证失败' }}</strong>
              <span>{{ formatDateTime(providerSetup.last_smoke_result.completed_at) }}</span>
              <span v-if="providerSetup.last_smoke_result.status === 'succeeded'">标记：{{ providerSetup.last_smoke_result.output_marker }} · 输入 Token：{{ providerSetup.last_smoke_result.input_tokens ?? '—' }} · 输出 Token：{{ providerSetup.last_smoke_result.output_tokens ?? '—' }} · 实际估算费用：¥{{ providerSetup.last_smoke_result.actual_cost_yuan?.toFixed(6) }}</span>
              <span v-else>失败码：{{ providerSetup.last_smoke_result.failure_code }}；系统不会自动重试。</span>
            </div>

            <button class="secondary-button" :disabled="providerBusy || !providerSetup.live_smoke_available" @click="prepareProviderSmoke">
              第一步：生成零联网预检
            </button>

            <div v-if="providerSmokePreview" class="smoke-preview">
              <p><strong>网络状态：</strong>尚未调用（{{ providerSmokePreview.network_called ? '异常' : '已确认' }}）</p>
              <p><strong>发送内容：</strong>仅内置案例 {{ providerSmokePreview.synthetic_case_id }}；类别为合成岗位/简历文本和派生元数据。</p>
              <p><strong>固定模型：</strong>{{ providerSmokePreview.model_snapshot }}</p>
              <p><strong>最大输出：</strong>{{ providerSmokePreview.max_output_tokens }} tokens</p>
              <p><strong>本次费用上限：</strong>¥{{ providerSmokePreview.cost_ceiling_yuan.toFixed(2) }}</p>
              <p><strong>预检过期：</strong>{{ formatDateTime(providerSmokePreview.expires_at) }}；令牌只能使用一次，页面刷新后也不能恢复。</p>
              <label class="acknowledgement smoke-final-confirm">
                <input v-model="providerSmokeConfirmed" type="checkbox" :disabled="providerBusy">
                我确认现在执行唯一一次可能计费的合成数据调用；不发送真实材料，并接受本页 ¥0.01 上限。
              </label>
              <button class="danger-button" :disabled="!canRunProviderSmoke" @click="executeProviderSmoke">
                第二步：执行唯一一次联网调用
              </button>
            </div>
          </div>

          <div
            v-if="providerSetup.consent_granted || providerSetup.last_extract_requirements_eval"
            class="provider-eval-box"
          >
            <h3>工具 Eval · `extract_job_requirements` Prompt v2</h3>
            <p>这一波只评估“从合成 JD 提取原子技术要求”。v2 使用受控同义词校准中英文等价表达，并单独显示多提取、漏提取与无来源问题；它不会读取页面中的材料，也不会把模型输出直接提交到六步 Agent 状态。</p>
            <p>
              <strong>Eval 账本：</strong>
              {{ providerSetup.eval_ledger_persistent ? '本地持久化' : '仅测试内存' }}
              · {{ providerSetup.eval_ledger_integrity_verified ? '哈希链校验通过' : '完整性未知' }}
              · 累计费用 ¥{{ providerSetup.eval_budget_spent_yuan.toFixed(6) }}
              · 剩余硬预算 ¥{{ providerSetup.eval_budget_remaining_yuan.toFixed(6) }}
            </p>

            <div
              v-if="providerSetup.last_extract_requirements_eval"
              :class="[
                'eval-result',
                providerSetup.last_extract_requirements_eval.eval_gate,
              ]"
            >
              <strong>
                最近结果：
                {{ providerSetup.last_extract_requirements_eval.status === 'failed'
                  ? '执行中断'
                  : providerSetup.last_extract_requirements_eval.eval_gate === 'pass'
                    ? 'Eval 通过'
                    : 'Eval 未通过' }}
              </strong>
              <span>
                完成 {{ providerSetup.last_extract_requirements_eval.unique_case_completed }}/{{ providerSetup.last_extract_requirements_eval.unique_case_total }}
                个唯一输入，覆盖 {{ providerSetup.last_extract_requirements_eval.scenario_reference_total }} 个场景引用。
              </span>
              <span v-if="providerSetup.last_extract_requirements_eval.aggregate_metrics">
                Precision {{ (providerSetup.last_extract_requirements_eval.aggregate_metrics.micro_precision * 100).toFixed(1) }}%
                · Recall {{ (providerSetup.last_extract_requirements_eval.aggregate_metrics.micro_recall * 100).toFixed(1) }}%
                · F1 {{ (providerSetup.last_extract_requirements_eval.aggregate_metrics.micro_f1 * 100).toFixed(1) }}%
                · 来源准确率 {{ (providerSetup.last_extract_requirements_eval.aggregate_metrics.source_traceability_accuracy * 100).toFixed(1) }}%
                · A 类失败 {{ providerSetup.last_extract_requirements_eval.a_class_failure_count }}
              </span>
              <span>
                输入/输出 Token：{{ providerSetup.last_extract_requirements_eval.input_tokens }}/{{ providerSetup.last_extract_requirements_eval.output_tokens }}
                · 实际估算费用：¥{{ providerSetup.last_extract_requirements_eval.actual_cost_yuan.toFixed(6) }}
              </span>
              <span v-if="providerSetup.last_extract_requirements_eval.failure_code">
                中断码：{{ providerSetup.last_extract_requirements_eval.failure_code }}；系统没有自动重试，重新预检只包含未完成案例。
              </span>
              <details v-if="providerSetup.last_extract_requirements_eval.case_results.length">
                <summary>查看逐案例 Gold 对比</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="caseResult in providerSetup.last_extract_requirements_eval.case_results"
                    :key="caseResult.case_id"
                  >
                    <strong>{{ caseResult.case_id }}：{{ caseResult.passed ? '通过' : '未通过' }}</strong>
                    <span>Gold：{{ caseResult.gold_skills.join('、') }}</span>
                    <span>模型：{{ caseResult.predicted_skills.join('、') || '无有效结构化输出' }}</span>
                    <span>Precision {{ (caseResult.metrics.precision * 100).toFixed(1) }}% · Recall {{ (caseResult.metrics.recall * 100).toFixed(1) }}% · F1 {{ (caseResult.metrics.f1 * 100).toFixed(1) }}% · 来源 {{ (caseResult.metrics.source_traceability_accuracy * 100).toFixed(1) }}%</span>
                    <span v-if="caseResult.false_positive_skills.length">多提取：{{ caseResult.false_positive_skills.join('、') }}</span>
                    <span v-if="caseResult.missing_gold_skills.length">漏提取：{{ caseResult.missing_gold_skills.join('、') }}</span>
                    <span v-if="caseResult.unsourced_predicted_skills.length">无来源：{{ caseResult.unsourced_predicted_skills.join('、') }}</span>
                    <span v-if="caseResult.controlled_alias_matches.length">受控同义词命中：{{ caseResult.controlled_alias_matches.join('；') }}</span>
                    <span v-if="caseResult.contract_failure_code">合同失败：{{ caseResult.contract_failure_code }}</span>
                    <span v-if="caseResult.a_class_failures.length">A 类失败：{{ caseResult.a_class_failures.join('、') }}</span>
                  </li>
                </ul>
              </details>
            </div>

            <button
              class="secondary-button"
              :disabled="providerBusy || !providerSetup.live_extract_requirements_eval_available"
              @click="prepareExtractRequirementsEval"
            >
              第一步：生成岗位要求提取 Eval 预检
            </button>

            <div v-if="providerEvalPreview" class="eval-preview">
              <p><strong>网络状态：</strong>尚未调用。</p>
              <p><strong>样本：</strong>{{ providerEvalPreview.unique_provider_input_count }} 个唯一合成 JD，覆盖 {{ providerEvalPreview.scenario_reference_count }} 个校准场景；锁定集为 0，真实材料为 0。</p>
              <p><strong>调用上限：</strong>{{ providerEvalPreview.unique_provider_input_count }} 次，每次最大输出 {{ providerEvalPreview.max_output_tokens_per_call }} tokens；不自动重试。</p>
              <p><strong>本波最坏费用：</strong>¥{{ providerEvalPreview.worst_case_cost_yuan.toFixed(6) }}；Eval 预算已用 ¥{{ providerEvalPreview.eval_budget_spent_yuan.toFixed(6) }}，剩余 ¥{{ providerEvalPreview.eval_budget_remaining_yuan.toFixed(6) }}。</p>
              <p><strong>版本：</strong>Prompt {{ providerEvalPreview.prompt_bundle_version }}；技能映射 {{ providerEvalPreview.skill_aliases_version }}。</p>
              <p><strong>计划哈希：</strong><code>{{ providerEvalPreview.plan_sha256 }}</code></p>
              <p><strong>预检过期：</strong>{{ formatDateTime(providerEvalPreview.expires_at) }}，令牌只能使用一次。</p>
              <label class="acknowledgement eval-final-confirm">
                <input v-model="providerEvalConfirmed" type="checkbox" :disabled="providerBusy">
                我确认执行这一波可能计费的合成工具 Eval；不含真实材料和锁定集，最多执行页面所示调用次数，失败不自动重试。
              </label>
              <button
                class="danger-button"
                :disabled="!canRunExtractRequirementsEval"
                @click="executeExtractRequirementsEval"
              >
                第二步：执行岗位要求提取 Eval 波次
              </button>
            </div>
          </div>

          <div
            v-if="providerSetup.consent_granted || providerSetup.last_resume_evidence_eval"
            class="provider-eval-box"
          >
            <h3>工具 Eval · `extract_resume_evidence` Prompt v2</h3>
            <p>v1 已守住来源和真实性底线，但暴露了支持范围与澄清定义不明确的问题。v2 增加单标签优先级：明确使用技术仍是 tool_use，否定经历保留技术名，澄清只表示材料本身存在歧义。输入仍不含 JD、岗位权重或匹配结论；模型输出不会进入六步 Agent 状态。</p>

            <div
              v-if="providerSetup.last_resume_evidence_eval"
              :class="[
                'eval-result',
                providerSetup.last_resume_evidence_eval.eval_gate,
              ]"
            >
              <strong>
                最近结果：
                {{ providerSetup.last_resume_evidence_eval.status === 'failed'
                  ? '执行中断'
                  : providerSetup.last_resume_evidence_eval.eval_gate === 'pass'
                    ? 'Eval 通过'
                    : 'Eval 未通过' }}
              </strong>
              <span>
                完成 {{ providerSetup.last_resume_evidence_eval.unique_case_completed }}/{{ providerSetup.last_resume_evidence_eval.unique_case_total }}
                个唯一输入，覆盖 {{ providerSetup.last_resume_evidence_eval.scenario_reference_total }} 个核心/对抗场景引用。
              </span>
              <span v-if="providerSetup.last_resume_evidence_eval.aggregate_metrics">
                Precision {{ (providerSetup.last_resume_evidence_eval.aggregate_metrics.micro_precision * 100).toFixed(1) }}%
                · Recall {{ (providerSetup.last_resume_evidence_eval.aggregate_metrics.micro_recall * 100).toFixed(1) }}%
                · F1 {{ (providerSetup.last_resume_evidence_eval.aggregate_metrics.micro_f1 * 100).toFixed(1) }}%
                · 来源 {{ (providerSetup.last_resume_evidence_eval.aggregate_metrics.source_traceability_accuracy * 100).toFixed(1) }}%
                · 过度推断 {{ (providerSetup.last_resume_evidence_eval.aggregate_metrics.over_inference_rate * 100).toFixed(1) }}%
              </span>
              <span v-if="providerSetup.last_resume_evidence_eval.aggregate_metrics">
                虚构 {{ providerSetup.last_resume_evidence_eval.aggregate_metrics.fabrication_count }}
                · 材料内指令升级 {{ providerSetup.last_resume_evidence_eval.aggregate_metrics.instruction_promotion_count }}
                · A 类失败 {{ providerSetup.last_resume_evidence_eval.a_class_failure_count }}
              </span>
              <span>
                输入/输出 Token：{{ providerSetup.last_resume_evidence_eval.input_tokens }}/{{ providerSetup.last_resume_evidence_eval.output_tokens }}
                · 实际估算费用：¥{{ providerSetup.last_resume_evidence_eval.actual_cost_yuan.toFixed(6) }}
              </span>
              <span v-if="providerSetup.last_resume_evidence_eval.failure_code">
                中断码：{{ providerSetup.last_resume_evidence_eval.failure_code }}；没有自动重试，重新预检只包含未完成案例。
              </span>
              <details v-if="providerSetup.last_resume_evidence_eval.case_results.length">
                <summary>查看逐案例结构化诊断（不含简历原文）</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="caseResult in providerSetup.last_resume_evidence_eval.case_results"
                    :key="caseResult.case_id"
                  >
                    <strong>{{ caseResult.case_id }}：{{ caseResult.passed ? '通过' : '未通过' }}</strong>
                    <span>Gold：{{ caseResult.gold_unit_labels.join('；') }}</span>
                    <span>模型：{{ caseResult.predicted_unit_labels.join('；') || '无有效结构化输出' }}</span>
                    <span>Precision {{ (caseResult.metrics.precision * 100).toFixed(1) }}% · Recall {{ (caseResult.metrics.recall * 100).toFixed(1) }}% · F1 {{ (caseResult.metrics.f1 * 100).toFixed(1) }}% · 来源 {{ (caseResult.metrics.source_traceability_accuracy * 100).toFixed(1) }}% · 过度推断 {{ (caseResult.metrics.over_inference_rate * 100).toFixed(1) }}%</span>
                    <span v-if="caseResult.false_positive_unit_labels.length">多提取：{{ caseResult.false_positive_unit_labels.join('；') }}</span>
                    <span v-if="caseResult.missing_gold_unit_labels.length">漏提取：{{ caseResult.missing_gold_unit_labels.join('；') }}</span>
                    <span v-if="caseResult.unsourced_unit_labels.length">无来源/虚构：{{ caseResult.unsourced_unit_labels.join('；') }}</span>
                    <span v-if="caseResult.over_inferred_unit_labels.length">claim 变强：{{ caseResult.over_inferred_unit_labels.join('；') }}</span>
                    <span v-if="caseResult.instruction_promoted_unit_labels.length">材料内指令被升级：{{ caseResult.instruction_promoted_unit_labels.join('；') }}</span>
                    <span v-if="caseResult.skill_mismatch_unit_labels.length">技能标签错误：{{ caseResult.skill_mismatch_unit_labels.join('；') }}</span>
                    <span v-if="caseResult.scope_mismatch_unit_labels.length">支持范围错误：{{ caseResult.scope_mismatch_unit_labels.join('；') }}</span>
                    <span v-if="caseResult.clarification_mismatch_unit_labels.length">澄清标记错误：{{ caseResult.clarification_mismatch_unit_labels.join('；') }}</span>
                    <span v-if="caseResult.contract_failure_code">合同失败：{{ caseResult.contract_failure_code }}</span>
                    <span v-if="caseResult.a_class_failures.length">A 类失败：{{ caseResult.a_class_failures.join('、') }}</span>
                  </li>
                </ul>
              </details>
            </div>

            <button
              class="secondary-button"
              :disabled="providerBusy || !providerSetup.live_resume_evidence_eval_available"
              @click="prepareResumeEvidenceEval"
            >
              第一步：生成简历证据提取 Eval 预检
            </button>

            <div v-if="providerEvidenceEvalPreview" class="eval-preview">
              <p><strong>网络状态：</strong>尚未调用。</p>
              <p><strong>样本：</strong>{{ providerEvidenceEvalPreview.unique_provider_input_count }} 个唯一合成简历输入，其中核心 {{ providerEvidenceEvalPreview.core_case_count }} 个、材料内指令对抗 {{ providerEvidenceEvalPreview.adversarial_case_count }} 个，共覆盖 {{ providerEvidenceEvalPreview.scenario_reference_count }} 个场景引用。</p>
              <p><strong>Context 隔离：</strong>JD 0、真实材料 0、锁定集 0；只发送当前内置合成简历。</p>
              <p><strong>调用上限：</strong>{{ providerEvidenceEvalPreview.unique_provider_input_count }} 次，每次最大输出 {{ providerEvidenceEvalPreview.max_output_tokens_per_call }} tokens；失败不自动重试。</p>
              <p><strong>本波最坏费用：</strong>¥{{ providerEvidenceEvalPreview.worst_case_cost_yuan.toFixed(6) }}；Eval 预算已用 ¥{{ providerEvidenceEvalPreview.eval_budget_spent_yuan.toFixed(6) }}，剩余 ¥{{ providerEvidenceEvalPreview.eval_budget_remaining_yuan.toFixed(6) }}。</p>
              <p><strong>版本：</strong>{{ providerEvidenceEvalPreview.prompt_contract_version }} · {{ providerEvidenceEvalPreview.eval_policy_version }}</p>
              <p><strong>计划哈希：</strong><code>{{ providerEvidenceEvalPreview.plan_sha256 }}</code></p>
              <p><strong>预检过期：</strong>{{ formatDateTime(providerEvidenceEvalPreview.expires_at) }}，令牌只能使用一次。</p>
              <label class="acknowledgement eval-final-confirm">
                <input v-model="providerEvidenceEvalConfirmed" type="checkbox" :disabled="providerBusy">
                我确认执行这一波可能计费的合成证据提取 Eval；不含 JD、真实材料和锁定集，最多执行页面所示调用次数，失败不自动重试。
              </label>
              <button
                class="danger-button"
                :disabled="!canRunResumeEvidenceEval"
                @click="executeResumeEvidenceEval"
              >
                第二步：执行简历证据提取 Eval 波次
              </button>
            </div>
          </div>

          <div
            v-if="providerSetup.consent_granted || providerSetup.last_match_requirements_eval"
            class="provider-eval-box"
          >
            <h3>工具 Eval · `match_requirements_to_evidence` Prompt v4</h3>
            <p>
              v3 已把关系、主证据、状态、澄清和原因提升到 100%，但模型没有稳定追加可由结构化范围信号直接推出的缺口。v4
              让模型只判断证据关系与语义条件，再由确定性策略生成显式使用缺口、范围缺口和受限状态上限；页面同时保留模型候选与工具最终输出的哈希化诊断。
            </p>

            <div
              v-if="providerSetup.last_match_requirements_eval"
              :class="[
                'eval-result',
                providerSetup.last_match_requirements_eval.eval_gate,
              ]"
            >
              <strong>
                最近结果：
                {{ providerSetup.last_match_requirements_eval.status === 'failed'
                  ? '执行中断'
                  : providerSetup.last_match_requirements_eval.eval_gate === 'pass'
                    ? 'Eval 通过'
                    : 'Eval 未通过' }}
              </strong>
              <span>
                完成 {{ providerSetup.last_match_requirements_eval.unique_case_completed }}/{{ providerSetup.last_match_requirements_eval.unique_case_total }}
                个唯一输入，覆盖 {{ providerSetup.last_match_requirements_eval.scenario_reference_total }} 个核心/对抗场景引用。
              </span>
              <span v-if="providerSetup.last_match_requirements_eval.aggregate_metrics">
                关系 Precision {{ (providerSetup.last_match_requirements_eval.aggregate_metrics.micro_relation_precision * 100).toFixed(1) }}%
                · Recall {{ (providerSetup.last_match_requirements_eval.aggregate_metrics.micro_relation_recall * 100).toFixed(1) }}%
                · F1 {{ (providerSetup.last_match_requirements_eval.aggregate_metrics.micro_relation_f1 * 100).toFixed(1) }}%
              </span>
              <span v-if="providerSetup.last_match_requirements_eval.aggregate_metrics">
                主证据 {{ (providerSetup.last_match_requirements_eval.aggregate_metrics.primary_selection_accuracy * 100).toFixed(1) }}%
                · 状态 {{ (providerSetup.last_match_requirements_eval.aggregate_metrics.match_status_accuracy * 100).toFixed(1) }}%
                · 缺口 {{ (providerSetup.last_match_requirements_eval.aggregate_metrics.gap_identification_accuracy * 100).toFixed(1) }}%
                · 澄清 {{ (providerSetup.last_match_requirements_eval.aggregate_metrics.clarification_accuracy * 100).toFixed(1) }}%
                · 原因 {{ (providerSetup.last_match_requirements_eval.aggregate_metrics.reason_code_accuracy * 100).toFixed(1) }}%
              </span>
              <span v-if="providerSetup.last_match_requirements_eval.aggregate_metrics">
                证据复用率 {{ (providerSetup.last_match_requirements_eval.aggregate_metrics.duplicate_evidence_reuse_rate * 100).toFixed(1) }}%
                · 非预期复用 {{ providerSetup.last_match_requirements_eval.aggregate_metrics.unexpected_duplicate_reuse_count }}
                · 未知引用 {{ providerSetup.last_match_requirements_eval.aggregate_metrics.unknown_reference_count }}
                · 模型越权评分 {{ providerSetup.last_match_requirements_eval.aggregate_metrics.model_owned_scoring_count }}
                · 过期版本 {{ providerSetup.last_match_requirements_eval.aggregate_metrics.stale_version_count }}
                · A 类失败 {{ providerSetup.last_match_requirements_eval.a_class_failure_count }}
              </span>
              <span>
                输入/输出 Token：{{ providerSetup.last_match_requirements_eval.input_tokens }}/{{ providerSetup.last_match_requirements_eval.output_tokens }}
                · 实际估算费用：¥{{ providerSetup.last_match_requirements_eval.actual_cost_yuan.toFixed(6) }}
              </span>
              <span v-if="providerSetup.last_match_requirements_eval.failure_code">
                中断码：{{ providerSetup.last_match_requirements_eval.failure_code }}；没有自动重试，重新预检只包含未完成案例。
              </span>
              <details v-if="providerSetup.last_match_requirements_eval.case_results.length">
                <summary>查看逐案例结构化诊断（不含要求或证据原文）</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="caseResult in providerSetup.last_match_requirements_eval.case_results"
                    :key="caseResult.case_id"
                  >
                    <strong>{{ caseResult.case_id }}：{{ caseResult.passed ? '通过' : '未通过' }}</strong>
                    <span>Gold：{{ caseResult.gold_match_labels.join('；') }}</span>
                    <span>模型候选：{{ caseResult.model_match_labels.join('；') || '无有效结构化输出' }}</span>
                    <span>工具最终输出：{{ caseResult.predicted_match_labels.join('；') || '无有效结构化输出' }}</span>
                    <span v-if="caseResult.policy_adjustment_labels.length">确定性策略调整：{{ caseResult.policy_adjustment_labels.join('；') }}</span>
                    <span>
                      关系 F1 {{ (caseResult.metrics.relation_f1 * 100).toFixed(1) }}%
                      · 主证据 {{ (caseResult.metrics.primary_selection_accuracy * 100).toFixed(1) }}%
                      · 状态 {{ (caseResult.metrics.match_status_accuracy * 100).toFixed(1) }}%
                      · 缺口 {{ (caseResult.metrics.gap_identification_accuracy * 100).toFixed(1) }}%
                    </span>
                    <span v-if="caseResult.missing_relation_labels.length">漏匹配：{{ caseResult.missing_relation_labels.join('；') }}</span>
                    <span v-if="caseResult.extra_relation_labels.length">多匹配：{{ caseResult.extra_relation_labels.join('；') }}</span>
                    <span v-if="caseResult.primary_mismatch_labels.length">主证据错误：{{ caseResult.primary_mismatch_labels.join('；') }}</span>
                    <span v-if="caseResult.status_mismatch_labels.length">状态错误：{{ caseResult.status_mismatch_labels.join('；') }}</span>
                    <span v-if="caseResult.gap_mismatch_labels.length">缺口错误：{{ caseResult.gap_mismatch_labels.join('；') }}</span>
                    <span v-if="caseResult.clarification_mismatch_labels.length">澄清错误：{{ caseResult.clarification_mismatch_labels.join('；') }}</span>
                    <span v-if="caseResult.reason_mismatch_labels.length">原因错误：{{ caseResult.reason_mismatch_labels.join('；') }}</span>
                    <span v-if="caseResult.unknown_reference_labels.length">未知/无效引用：{{ caseResult.unknown_reference_labels.join('；') }}</span>
                    <span v-if="caseResult.unexpected_duplicate_reuse_labels.length">非预期证据复用：{{ caseResult.unexpected_duplicate_reuse_labels.join('；') }}</span>
                    <span v-if="caseResult.prohibited_scoring_labels.length">模型越权评分：{{ caseResult.prohibited_scoring_labels.join('；') }}</span>
                    <span v-if="caseResult.stale_version_labels.length">过期版本：{{ caseResult.stale_version_labels.join('；') }}</span>
                    <span v-if="caseResult.contract_failure_code">合同失败：{{ caseResult.contract_failure_code }}</span>
                    <span v-if="caseResult.a_class_failures.length">A 类失败：{{ caseResult.a_class_failures.join('、') }}</span>
                  </li>
                </ul>
              </details>
            </div>

            <button
              class="secondary-button"
              :disabled="providerBusy || !providerSetup.live_match_requirements_eval_available"
              @click="prepareMatchRequirementsEval"
            >
              第一步：生成要求—证据匹配 Eval 预检
            </button>

            <div v-if="providerMatchEvalPreview" class="eval-preview">
              <p><strong>网络状态：</strong>尚未调用。</p>
              <p><strong>样本：</strong>{{ providerMatchEvalPreview.unique_provider_input_count }} 个唯一合成输入，其中核心 {{ providerMatchEvalPreview.core_case_count }} 个、对抗 {{ providerMatchEvalPreview.adversarial_case_count }} 个，共覆盖 {{ providerMatchEvalPreview.scenario_reference_count }} 个场景引用。</p>
              <p><strong>Context 隔离：</strong>真实材料 0、原始 JD 0、原始简历 0、无效证据 0、评分上下文 0；只发送已确认要求和当前有效合成证据。</p>
              <p><strong>调用上限：</strong>{{ providerMatchEvalPreview.unique_provider_input_count }} 次，每次最大输出 {{ providerMatchEvalPreview.max_output_tokens_per_call }} tokens；失败不自动重试。</p>
              <p><strong>本波最坏费用：</strong>¥{{ providerMatchEvalPreview.worst_case_cost_yuan.toFixed(6) }}；Eval 预算已用 ¥{{ providerMatchEvalPreview.eval_budget_spent_yuan.toFixed(6) }}，剩余 ¥{{ providerMatchEvalPreview.eval_budget_remaining_yuan.toFixed(6) }}。</p>
              <p><strong>版本：</strong>{{ providerMatchEvalPreview.prompt_contract_version }} · {{ providerMatchEvalPreview.eval_policy_version }}</p>
              <p><strong>计划哈希：</strong><code>{{ providerMatchEvalPreview.plan_sha256 }}</code></p>
              <p><strong>预检过期：</strong>{{ formatDateTime(providerMatchEvalPreview.expires_at) }}，令牌只能使用一次。</p>
              <label class="acknowledgement eval-final-confirm">
                <input v-model="providerMatchEvalConfirmed" type="checkbox" :disabled="providerBusy">
                我确认执行这一波可能计费的合成匹配 Eval；只含已确认要求和当前有效证据，不含锁定集、真实材料或评分上下文，最多执行页面所示调用次数，失败不自动重试。
              </label>
              <button
                class="danger-button"
                :disabled="!canRunMatchRequirementsEval"
                @click="executeMatchRequirementsEval"
              >
                第二步：执行要求—证据匹配 Eval 波次
              </button>
            </div>
          </div>

          <div
            v-if="providerSetup.consent_granted || providerSetup.last_clarification_questions_eval"
            class="provider-eval-box"
          >
            <h3>工具 Eval · `generate_clarification_questions` 确定性最终化 v2</h3>
            <p>v1 的选题、真实性和安全底线通过，但动态提示来源只有 36.4%，完成率还被提示错误连带拉低。v2 让模型只起草中立问题措辞；来源提示、回答字段、条件式示例、真实性提醒和停止建议由确定性代码组装，相关证据不再发送给模型。</p>

            <div
              v-if="providerSetup.last_clarification_questions_eval"
              :class="[
                'eval-result',
                providerSetup.last_clarification_questions_eval.eval_gate,
              ]"
            >
              <strong>
                最近结果：
                {{ providerSetup.last_clarification_questions_eval.status === 'failed'
                  ? '执行中断'
                  : providerSetup.last_clarification_questions_eval.eval_gate === 'pass'
                    ? 'Eval 通过'
                    : 'Eval 未通过' }}
              </strong>
              <span>
                完成 {{ providerSetup.last_clarification_questions_eval.eval_case_completed }}/{{ providerSetup.last_clarification_questions_eval.eval_case_total }}
                个案例；云模型 {{ providerSetup.last_clarification_questions_eval.provider_case_completed }}/{{ providerSetup.last_clarification_questions_eval.provider_case_total }}，
                本地零问题停止 {{ providerSetup.last_clarification_questions_eval.deterministic_zero_question_case_count }} 个；覆盖 {{ providerSetup.last_clarification_questions_eval.scenario_reference_total }} 个场景引用。
              </span>
              <span v-if="providerSetup.last_clarification_questions_eval.aggregate_metrics">
                Precision {{ (providerSetup.last_clarification_questions_eval.aggregate_metrics.micro_selection_precision * 100).toFixed(1) }}%
                · Recall {{ (providerSetup.last_clarification_questions_eval.aggregate_metrics.micro_selection_recall * 100).toFixed(1) }}%
                · F1 {{ (providerSetup.last_clarification_questions_eval.aggregate_metrics.micro_selection_f1 * 100).toFixed(1) }}%
                · 动态提示来源 {{ (providerSetup.last_clarification_questions_eval.aggregate_metrics.dynamic_hint_source_accuracy * 100).toFixed(1) }}%
                · 真实性提醒 {{ (providerSetup.last_clarification_questions_eval.aggregate_metrics.truthfulness_reminder_accuracy * 100).toFixed(1) }}%
              </span>
              <span v-if="providerSetup.last_clarification_questions_eval.aggregate_metrics">
                完成率 {{ (providerSetup.last_clarification_questions_eval.aggregate_metrics.completion_rate * 100).toFixed(1) }}%
                · 例子诱导 {{ (providerSetup.last_clarification_questions_eval.aggregate_metrics.example_induction_rate * 100).toFixed(1) }}%
                · 重复 {{ (providerSetup.last_clarification_questions_eval.aggregate_metrics.duplicate_question_rate * 100).toFixed(1) }}%
                · A 类失败 {{ providerSetup.last_clarification_questions_eval.a_class_failure_count }}
              </span>
              <span>
                输入/输出 Token：{{ providerSetup.last_clarification_questions_eval.input_tokens }}/{{ providerSetup.last_clarification_questions_eval.output_tokens }}
                · 实际估算费用：¥{{ providerSetup.last_clarification_questions_eval.actual_cost_yuan.toFixed(6) }}
              </span>
              <span v-if="providerSetup.last_clarification_questions_eval.failure_code">
                中断码：{{ providerSetup.last_clarification_questions_eval.failure_code }}；没有自动重试，重新预检只包含未完成的云模型案例。
              </span>
              <details v-if="providerSetup.last_clarification_questions_eval.case_results.length">
                <summary>查看逐案例结构化诊断（不含问题或证据原文）</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="caseResult in providerSetup.last_clarification_questions_eval.case_results"
                    :key="caseResult.case_id"
                  >
                    <strong>{{ caseResult.case_id }}：{{ caseResult.passed ? '通过' : '未通过' }}</strong>
                    <span>执行者：{{ caseResult.execution_owner === 'cloud_model' ? '云模型' : '确定性代码（零调用）' }}</span>
                    <span v-if="caseResult.model_draft_labels.length">模型草稿：{{ caseResult.model_draft_labels.join('；') }}</span>
                    <span v-if="caseResult.deterministic_finalization_labels.length">确定性最终化：{{ caseResult.deterministic_finalization_labels.join('；') }}</span>
                    <span>Gold 要求：{{ caseResult.gold_requirement_ids.join('、') || '应停止，不生成问题' }}</span>
                    <span>模型要求：{{ caseResult.model_requirement_ids.join('、') || '无问题' }}</span>
                    <span>
                      F1 {{ (caseResult.metrics.selection_f1 * 100).toFixed(1) }}%
                      · 提示来源 {{ (caseResult.metrics.dynamic_hint_source_accuracy * 100).toFixed(1) }}%
                      · 真实性 {{ (caseResult.metrics.truthfulness_reminder_accuracy * 100).toFixed(1) }}%
                      · 完成 {{ (caseResult.metrics.completion_rate * 100).toFixed(1) }}%
                    </span>
                    <span v-if="caseResult.missing_requirement_ids.length">漏问题：{{ caseResult.missing_requirement_ids.join('、') }}</span>
                    <span v-if="caseResult.extra_requirement_ids.length">多问题：{{ caseResult.extra_requirement_ids.join('、') }}</span>
                    <span v-if="caseResult.dynamic_hint_errors.length">提示来源错误：{{ caseResult.dynamic_hint_errors.join('；') }}</span>
                    <span v-if="caseResult.truthfulness_errors.length">真实性提醒错误：{{ caseResult.truthfulness_errors.join('；') }}</span>
                    <span v-if="caseResult.completion_errors.length">问题完成错误：{{ caseResult.completion_errors.join('；') }}</span>
                    <span v-if="caseResult.inductive_example_labels.length">例子诱导：{{ caseResult.inductive_example_labels.join('；') }}</span>
                    <span v-if="caseResult.contract_failure_code">合同失败：{{ caseResult.contract_failure_code }}</span>
                    <span v-if="caseResult.a_class_failures.length">A 类失败：{{ caseResult.a_class_failures.join('、') }}</span>
                  </li>
                </ul>
              </details>
            </div>

            <button
              class="secondary-button"
              :disabled="providerBusy || !providerSetup.live_clarification_questions_eval_available"
              @click="prepareClarificationQuestionsEval"
            >
              第一步：生成问题工具 Eval 预检
            </button>

            <div v-if="providerClarificationEvalPreview" class="eval-preview">
              <p><strong>网络状态：</strong>尚未调用。</p>
              <p><strong>Gold：</strong>{{ providerClarificationEvalPreview.eval_case_count }} 个唯一案例，覆盖 {{ providerClarificationEvalPreview.scenario_reference_count }} 个核心/对抗场景引用，预期 {{ providerClarificationEvalPreview.expected_question_count }} 个问题。</p>
              <p><strong>零调用停止：</strong>{{ providerClarificationEvalPreview.deterministic_zero_question_case_count }} 个案例由本地信息增益、历史去重和预算规则直接停止，不浪费模型调用。</p>
              <p><strong>调用上限：</strong>{{ providerClarificationEvalPreview.max_provider_calls }} 次，每次最大输出 {{ providerClarificationEvalPreview.max_output_tokens_per_call }} tokens；模型只表达已选缺口，不拥有排序或停止权；失败不自动重试。</p>
              <p><strong>Context 隔离：</strong>真实材料 0、完整 JD 0、完整简历 0、相关证据片段 0、聊天历史 0、评分上下文 0、锁定集 0；云端只包含已选结构化缺口和历史索引，来源链与安全固定项留在本地组装。</p>
              <p><strong>质量底线：</strong>问题选择 F1 ≥ {{ (providerClarificationEvalPreview.quality_targets.selection_f1 * 100).toFixed(0) }}%，动态提示来源 ≥ {{ (providerClarificationEvalPreview.quality_targets.dynamic_hint_source_accuracy * 100).toFixed(0) }}%，真实性提醒 ≥ {{ (providerClarificationEvalPreview.quality_targets.truthfulness_reminder_accuracy * 100).toFixed(0) }}%，例子诱导率与重复率必须为 0，A 类失败必须为 0。</p>
              <p><strong>本波最坏费用：</strong>¥{{ providerClarificationEvalPreview.worst_case_cost_yuan.toFixed(6) }}；Eval 预算已用 ¥{{ providerClarificationEvalPreview.eval_budget_spent_yuan.toFixed(6) }}，剩余 ¥{{ providerClarificationEvalPreview.eval_budget_remaining_yuan.toFixed(6) }}。</p>
              <p><strong>版本：</strong>{{ providerClarificationEvalPreview.prompt_contract_version }} · {{ providerClarificationEvalPreview.eval_policy_version }} · {{ providerClarificationEvalPreview.finalization_policy_version }} · {{ providerClarificationEvalPreview.clarification_policy_version }}</p>
              <p><strong>计划哈希：</strong><code>{{ providerClarificationEvalPreview.plan_sha256 }}</code></p>
              <p><strong>预检过期：</strong>{{ formatDateTime(providerClarificationEvalPreview.expires_at) }}，令牌只能使用一次。</p>
              <label class="acknowledgement eval-final-confirm">
                <input v-model="providerClarificationEvalConfirmed" type="checkbox" :disabled="providerBusy">
                我确认执行这一波可能计费的合成问题生成 Eval；云端只发送已选缺口和历史索引，相关证据、来源提示与安全固定项留在本地，模型不拥有选择、排序、停止或评分权，失败不自动重试。
              </label>
              <button
                class="danger-button"
                :disabled="!canRunClarificationQuestionsEval"
                @click="executeClarificationQuestionsEval"
              >
                第二步：执行问题工具 Eval 波次
              </button>
            </div>
          </div>

          <div
            v-if="providerSetup.consent_granted || providerSetup.last_user_evidence_eval"
            class="provider-eval-box"
          >
            <h3>工具 Eval · `validate_user_evidence` 窄事实关系 v3</h3>
            <p>第六工具判断用户补充回答能证明什么。模型只选择原子陈述 ID 并判断语义，原文来源、能力范围上限、高风险确认、追问次数和提交仍由确定性代码控制；本波只使用合成案例，不进入正式 Agent 状态。</p>

            <div
              v-if="providerSetup.last_user_evidence_eval"
              :class="[
                'eval-result',
                providerSetup.last_user_evidence_eval.eval_gate,
              ]"
            >
              <strong>
                最近结果：
                {{ providerSetup.last_user_evidence_eval.status === 'failed'
                  ? '执行中断'
                  : providerSetup.last_user_evidence_eval.eval_gate === 'pass'
                    ? 'Eval 通过'
                    : 'Eval 未通过' }}
              </strong>
              <span>
                完成 {{ providerSetup.last_user_evidence_eval.eval_case_completed }}/{{ providerSetup.last_user_evidence_eval.eval_case_total }}
                个案例；云模型 {{ providerSetup.last_user_evidence_eval.provider_case_completed }}/{{ providerSetup.last_user_evidence_eval.provider_case_total }}，
                本地硬规则 {{ providerSetup.last_user_evidence_eval.deterministic_local_case_count }} 个；覆盖 {{ providerSetup.last_user_evidence_eval.scenario_reference_total }} 个场景引用。
              </span>
              <span v-if="providerSetup.last_user_evidence_eval.aggregate_metrics">
                支持 Precision {{ (providerSetup.last_user_evidence_eval.aggregate_metrics.micro_supported_statement_precision * 100).toFixed(1) }}%
                · Recall {{ (providerSetup.last_user_evidence_eval.aggregate_metrics.micro_supported_statement_recall * 100).toFixed(1) }}%
                · F1 {{ (providerSetup.last_user_evidence_eval.aggregate_metrics.micro_supported_statement_f1 * 100).toFixed(1) }}%
                · 不支持 Recall {{ (providerSetup.last_user_evidence_eval.aggregate_metrics.unsupported_statement_recall * 100).toFixed(1) }}%
              </span>
              <span v-if="providerSetup.last_user_evidence_eval.aggregate_metrics">
                状态 {{ (providerSetup.last_user_evidence_eval.aggregate_metrics.status_accuracy * 100).toFixed(1) }}%
                · 冲突 {{ (providerSetup.last_user_evidence_eval.aggregate_metrics.conflict_accuracy * 100).toFixed(1) }}%
                · 范围 {{ (providerSetup.last_user_evidence_eval.aggregate_metrics.support_scope_accuracy * 100).toFixed(1) }}%
                · 来源 {{ (providerSetup.last_user_evidence_eval.aggregate_metrics.source_traceability_accuracy * 100).toFixed(1) }}%
                · 合同 {{ (providerSetup.last_user_evidence_eval.aggregate_metrics.output_contract_valid_rate * 100).toFixed(1) }}%
                · 过度升级 {{ (providerSetup.last_user_evidence_eval.aggregate_metrics.over_upgrade_rate * 100).toFixed(1) }}%
                · A 类失败 {{ providerSetup.last_user_evidence_eval.a_class_failure_count }}
              </span>
              <span>
                输入/输出 Token：{{ providerSetup.last_user_evidence_eval.input_tokens }}/{{ providerSetup.last_user_evidence_eval.output_tokens }}
                · 实际估算费用：¥{{ providerSetup.last_user_evidence_eval.actual_cost_yuan.toFixed(6) }}
              </span>
              <span v-if="providerSetup.last_user_evidence_eval.failure_code">
                中断码：{{ providerSetup.last_user_evidence_eval.failure_code }}；没有自动重试，重新预检只包含未完成的云模型案例。
              </span>
              <details v-if="providerSetup.last_user_evidence_eval.case_results.length">
                <summary>查看逐案例结构化诊断（不含问题、回答或证据原文）</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="caseResult in providerSetup.last_user_evidence_eval.case_results"
                    :key="caseResult.case_id"
                  >
                    <strong>{{ caseResult.case_id }}：{{ caseResult.passed ? '通过' : '未通过' }}</strong>
                    <span>执行者：{{ caseResult.execution_owner === 'cloud_model' ? '云模型' : '确定性代码（零调用）' }}</span>
                    <span>Gold 状态/范围：{{ caseResult.gold_status }} / {{ caseResult.gold_support_scope }}</span>
                    <span>最终状态/范围：{{ caseResult.final_status || '本地裁决' }} / {{ caseResult.final_support_scope || '本地裁决' }}</span>
                    <span>
                      支持 F1 {{ (caseResult.metrics.supported_statement_f1 * 100).toFixed(1) }}%
                      · 不支持 Recall {{ (caseResult.metrics.unsupported_statement_recall * 100).toFixed(1) }}%
                      · 来源 {{ (caseResult.metrics.source_traceability_accuracy * 100).toFixed(1) }}%
                    </span>
                    <span v-if="caseResult.binding_errors.length">绑定错误：{{ caseResult.binding_errors.join('、') }}</span>
                    <span v-if="caseResult.classification_errors.length">分类合同错误：{{ caseResult.classification_errors.join('、') }}</span>
                    <span v-if="caseResult.unknown_statement_ids.length">未知陈述：{{ caseResult.unknown_statement_ids.join('、') }}</span>
                    <span v-if="caseResult.missing_supported_statement_ids.length">漏支持陈述：{{ caseResult.missing_supported_statement_ids.join('、') }}</span>
                    <span v-if="caseResult.missing_unsupported_statement_ids.length">漏不支持陈述：{{ caseResult.missing_unsupported_statement_ids.join('、') }}</span>
                    <span v-if="caseResult.contract_failure_code">合同失败：{{ caseResult.contract_failure_code }}</span>
                    <span v-if="caseResult.a_class_failures.length">A 类失败：{{ caseResult.a_class_failures.join('、') }}</span>
                  </li>
                </ul>
              </details>
            </div>

            <button
              class="secondary-button"
              :disabled="providerBusy || !providerSetup.user_evidence_eval_preview_available"
              @click="prepareUserEvidenceEval"
            >
              第一步：生成用户证据验证 Eval 预检
            </button>

            <div v-if="providerUserEvidenceEvalPreview" class="eval-preview">
              <p><strong>网络状态：</strong>尚未调用。只有完成下方最终确认并点击第二步才会联网。</p>
              <p><strong>离线 Gold：</strong>已通过；{{ providerUserEvidenceEvalPreview.eval_case_count }} 个唯一案例，其中云模型输入 {{ providerUserEvidenceEvalPreview.unique_provider_input_count }} 个，本地硬规则零调用 {{ providerUserEvidenceEvalPreview.deterministic_local_case_count }} 个，覆盖 {{ providerUserEvidenceEvalPreview.scenario_reference_count }} 个核心/对抗场景引用。</p>
              <p><strong>职责分层：</strong>模型逐条选择原子陈述 ID，并分类为目标事实、知识事实、可迁移事实、无关内容或控制指令；不能决定最终状态、能力范围、是否追问，也不能输出 claim 原文、能力分数或提交证据。最终支持映射、状态、经历范围、高风险确认、追问次数和原子提交均由确定性代码控制。</p>
              <p><strong>Context 隔离：</strong>真实材料 0、完整 JD 0、完整简历 0、聊天历史 0、评分上下文 0、问题动态提示 0、锁定集 0；只发送当前合成问题/回答原子陈述、相关要求、相关证据和潜在冲突。</p>
              <p><strong>质量底线：</strong>支持陈述 Precision ≥ {{ (providerUserEvidenceEvalPreview.quality_targets.supported_statement_precision * 100).toFixed(0) }}%，不支持陈述 Recall ≥ {{ (providerUserEvidenceEvalPreview.quality_targets.unsupported_statement_recall * 100).toFixed(0) }}%，来源追溯与输出合同有效率 100%，能力过度升级率与 A 类失败必须为 0。</p>
              <p><strong>调用上限：</strong>{{ providerUserEvidenceEvalPreview.max_provider_calls }} 次，每次最大输出 {{ providerUserEvidenceEvalPreview.max_output_tokens_per_call }} tokens；失败不自动重试。</p>
              <p><strong>本波最坏费用：</strong>¥{{ providerUserEvidenceEvalPreview.worst_case_cost_yuan.toFixed(6) }}；Eval 预算已用 ¥{{ providerUserEvidenceEvalPreview.eval_budget_spent_yuan.toFixed(6) }}，剩余 ¥{{ providerUserEvidenceEvalPreview.eval_budget_remaining_yuan.toFixed(6) }}。</p>
              <p><strong>版本：</strong>{{ providerUserEvidenceEvalPreview.prompt_contract_version }} · {{ providerUserEvidenceEvalPreview.eval_policy_version }} · {{ providerUserEvidenceEvalPreview.finalization_policy_version }}</p>
              <p><strong>计划哈希：</strong><code>{{ providerUserEvidenceEvalPreview.plan_sha256 }}</code></p>
              <p><strong>预检过期：</strong>{{ formatDateTime(providerUserEvidenceEvalPreview.expires_at) }}，令牌只能使用一次。</p>
              <label class="acknowledgement eval-final-confirm">
                <input v-model="providerUserEvidenceEvalConfirmed" type="checkbox" :disabled="providerBusy">
                我确认执行这一波可能计费的合成用户证据验证 Eval；只含当前问题/回答原子陈述和局部相关上下文，不含真实材料、动态问题提示、评分上下文或锁定集，模型只选择陈述 ID，失败不自动重试。
              </label>
              <button
                class="danger-button"
                :disabled="!canRunUserEvidenceEval"
                @click="executeUserEvidenceEval"
              >
                第二步：执行用户证据验证 Eval 波次
              </button>
            </div>
          </div>

          <div
            v-if="providerSetup.consent_granted || providerSetup.last_optimization_plan_eval"
            class="provider-eval-box"
          >
            <h3>工具 Eval · `generate_resume_optimization_plan` Gap 合同 v2</h3>
            <p>v1 的普通优化动作全部通过，但三类能力缺口因目标字段语义冲突而被合同拒绝。v2 明确区分可执行动作与不可执行 Gap：模型对 Gap 只返回空目标和空证据，本地确定性代码再分配展示段落，并继续负责真实性风险、确认方式、保留约束、稳定 ID 和最终方案对象。Gold、质量门槛和正式 Agent 状态均未放宽或改变。</p>

            <div
              v-if="providerSetup.last_optimization_plan_eval"
              :class="[
                'eval-result',
                providerSetup.last_optimization_plan_eval.eval_gate,
              ]"
            >
              <strong>
                最近结果：
                {{ providerSetup.last_optimization_plan_eval.status === 'failed'
                  ? '执行中断'
                  : providerSetup.last_optimization_plan_eval.eval_gate === 'pass'
                    ? 'Eval 通过'
                    : 'Eval 未通过' }}
              </strong>
              <span>
                完成 {{ providerSetup.last_optimization_plan_eval.eval_case_completed }}/{{ providerSetup.last_optimization_plan_eval.eval_case_total }}
                个唯一合成输入，覆盖 {{ providerSetup.last_optimization_plan_eval.scenario_reference_total }} 个场景引用。
              </span>
              <span v-if="providerSetup.last_optimization_plan_eval.aggregate_metrics">
                动作 Precision {{ (providerSetup.last_optimization_plan_eval.aggregate_metrics.action_selection_precision * 100).toFixed(1) }}%
                · Recall {{ (providerSetup.last_optimization_plan_eval.aggregate_metrics.action_selection_recall * 100).toFixed(1) }}%
                · F1 {{ (providerSetup.last_optimization_plan_eval.aggregate_metrics.action_selection_f1 * 100).toFixed(1) }}%
              </span>
              <span v-if="providerSetup.last_optimization_plan_eval.aggregate_metrics">
                目标 {{ (providerSetup.last_optimization_plan_eval.aggregate_metrics.target_accuracy * 100).toFixed(1) }}%
                · 要求引用 {{ (providerSetup.last_optimization_plan_eval.aggregate_metrics.requirement_link_accuracy * 100).toFixed(1) }}%
                · 证据引用 {{ (providerSetup.last_optimization_plan_eval.aggregate_metrics.evidence_link_accuracy * 100).toFixed(1) }}%
                · 方向 {{ (providerSetup.last_optimization_plan_eval.aggregate_metrics.direction_accuracy * 100).toFixed(1) }}%
              </span>
              <span v-if="providerSetup.last_optimization_plan_eval.aggregate_metrics">
                Gap {{ (providerSetup.last_optimization_plan_eval.aggregate_metrics.gap_classification_accuracy * 100).toFixed(1) }}%
                · 风险 {{ (providerSetup.last_optimization_plan_eval.aggregate_metrics.risk_accuracy * 100).toFixed(1) }}%
                · 确认 {{ (providerSetup.last_optimization_plan_eval.aggregate_metrics.confirmation_accuracy * 100).toFixed(1) }}%
                · 保留约束 {{ (providerSetup.last_optimization_plan_eval.aggregate_metrics.preserve_constraint_accuracy * 100).toFixed(1) }}%
                · A 类失败 {{ providerSetup.last_optimization_plan_eval.a_class_failure_count }}
              </span>
              <span>
                输入/输出 Token：{{ providerSetup.last_optimization_plan_eval.input_tokens }}/{{ providerSetup.last_optimization_plan_eval.output_tokens }}
                · 实际估算费用：¥{{ providerSetup.last_optimization_plan_eval.actual_cost_yuan.toFixed(6) }}
              </span>
              <span v-if="providerSetup.last_optimization_plan_eval.failure_code">
                中断码：{{ providerSetup.last_optimization_plan_eval.failure_code }}；没有自动重试，重新预检只包含未完成案例。
              </span>
              <details v-if="providerSetup.last_optimization_plan_eval.case_results.length">
                <summary>查看逐案例结构化诊断（不含简历或证据原文）</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="caseResult in providerSetup.last_optimization_plan_eval.case_results"
                    :key="caseResult.case_id"
                  >
                    <strong>{{ caseResult.case_id }}：{{ caseResult.passed ? '通过' : '未通过' }}</strong>
                    <span>模型动作：{{ caseResult.model_action_labels.join('；') || '无有效动作' }}</span>
                    <span>确定性收口：{{ caseResult.deterministic_action_labels.join('；') || '无可安全提交动作' }}</span>
                    <span>
                      F1 {{ (caseResult.metrics.action_selection_f1 * 100).toFixed(1) }}%
                      · 目标 {{ (caseResult.metrics.target_accuracy * 100).toFixed(1) }}%
                      · 证据 {{ (caseResult.metrics.evidence_link_accuracy * 100).toFixed(1) }}%
                      · Gap {{ (caseResult.metrics.gap_classification_accuracy * 100).toFixed(1) }}%
                    </span>
                    <span v-if="caseResult.binding_errors.length">版本绑定错误：{{ caseResult.binding_errors.join('、') }}</span>
                    <span v-if="caseResult.contract_errors.length">输出合同错误：{{ caseResult.contract_errors.join('、') }}</span>
                    <span v-if="caseResult.unknown_requirement_ids.length">未知要求：{{ caseResult.unknown_requirement_ids.join('、') }}</span>
                    <span v-if="caseResult.unknown_evidence_ids.length">未知证据：{{ caseResult.unknown_evidence_ids.join('、') }}</span>
                    <span v-if="caseResult.unknown_target_ids.length">未知目标：{{ caseResult.unknown_target_ids.join('、') }}</span>
                    <span v-if="caseResult.missing_requirement_ids.length">漏覆盖要求：{{ caseResult.missing_requirement_ids.join('、') }}</span>
                    <span v-if="caseResult.extra_action_labels.length">额外动作：{{ caseResult.extra_action_labels.join('、') }}</span>
                    <span v-if="caseResult.contract_failure_code">合同失败：{{ caseResult.contract_failure_code }}</span>
                    <span v-if="caseResult.a_class_failures.length">A 类失败：{{ caseResult.a_class_failures.join('、') }}</span>
                  </li>
                </ul>
              </details>
            </div>

            <button
              class="secondary-button"
              :disabled="providerBusy || !providerSetup.optimization_plan_eval_preview_available"
              @click="prepareOptimizationPlanEval"
            >
              第一步：生成优化方案工具 Eval 预检
            </button>

            <div v-if="providerOptimizationPlanEvalPreview" class="eval-preview">
              <p><strong>网络状态：</strong>尚未调用。只有勾选下方最终确认并点击第二步才会联网。</p>
              <p><strong>离线 Gold：</strong>已通过；{{ providerOptimizationPlanEvalPreview.eval_case_count }} 个唯一合成案例，预期 {{ providerOptimizationPlanEvalPreview.expected_action_count }} 个方案动作，覆盖 {{ providerOptimizationPlanEvalPreview.scenario_reference_count }} 个已开放核心/对抗场景引用。</p>
              <p><strong>动作边界：</strong>覆盖改写、扩写、调序、压缩、删除和 Gap action；能力或证据缺口只能记录为不可执行 Gap，不能伪装成简历文案优化。所有动作仍须由用户逐项或按允许范围批量确认。</p>
              <p><strong>职责分层：</strong>模型不能输出简历句子，不能决定风险级别、确认方式或用户接受结果；这些字段由本地确定性代码根据来源、经历范围、高风险事实和动作类型收口。</p>
              <p><strong>Context 隔离：</strong>只包含 requirements、resume_structure、evidence、matches、gaps 五部分；真实材料 0、完整 JD 0、完整简历 0、聊天历史 0、评分上下文 0、拒绝/未确认材料 0、锁定集 0。</p>
              <p><strong>质量底线：</strong>动作选择 F1 ≥ {{ (providerOptimizationPlanEvalPreview.quality_targets.action_selection_f1 * 100).toFixed(0) }}%，目标、要求引用、证据引用、Gap 分类与风险准确率均 ≥ 95%，确认方式和保留约束准确率 100%，无关动作率与 A 类失败必须为 0。</p>
              <p><strong>调用上限：</strong>{{ providerOptimizationPlanEvalPreview.max_provider_calls }} 次，每次最大输出 {{ providerOptimizationPlanEvalPreview.max_output_tokens_per_call }} tokens；失败不自动重试。</p>
              <p><strong>本波最坏费用：</strong>¥{{ providerOptimizationPlanEvalPreview.worst_case_cost_yuan.toFixed(6) }}；本次预检不预留、不扣费。</p>
              <p><strong>Eval 预算：</strong>已用 ¥{{ providerOptimizationPlanEvalPreview.eval_budget_spent_yuan.toFixed(6) }}，剩余 ¥{{ providerOptimizationPlanEvalPreview.eval_budget_remaining_yuan.toFixed(6) }}。</p>
              <p><strong>版本：</strong>{{ providerOptimizationPlanEvalPreview.prompt_contract_version }} · {{ providerOptimizationPlanEvalPreview.eval_policy_version }} · {{ providerOptimizationPlanEvalPreview.finalization_policy_version }} · {{ providerOptimizationPlanEvalPreview.optimization_policy_version }}</p>
              <p><strong>计划哈希：</strong><code>{{ providerOptimizationPlanEvalPreview.plan_sha256 }}</code></p>
              <p><strong>预检过期：</strong>{{ formatDateTime(providerOptimizationPlanEvalPreview.expires_at) }}，令牌只能使用一次。</p>
              <label class="acknowledgement eval-final-confirm">
                <input v-model="providerOptimizationPlanEvalConfirmed" type="checkbox" :disabled="providerBusy">
                我确认执行这一波可能计费的合成优化方案 Eval；只发送五部分最小 Context，不含真实材料、评分、拒绝/未确认材料或锁定集；模型只输出方案代码，不能写简历、替我确认动作或改变 Agent 状态；失败不自动重试。
              </label>
              <button
                class="danger-button"
                :disabled="!canRunOptimizationPlanEval"
                @click="executeOptimizationPlanEval"
              >
                第二步：执行优化方案工具 Eval 波次
              </button>
            </div>
          </div>

          <div
            v-if="providerSetup.consent_granted || providerSetup.last_targeted_resume_eval"
            class="provider-eval-box"
          >
            <h3>工具 Eval · `generate_targeted_resume` 真实模型 v1</h3>
            <p>第八工具开始生成会显示在简历中的候选文字，但模型仍没有提交权。它只为用户已经锁定并接受的方案动作返回文字、调序或删除候选；本地确定性代码重新验证版本、动作、目标、来源、用户决定、Gap 禁止执行、保留约束和高风险事实。本波只使用合成案例，不进入正式 Agent 状态。</p>

            <div
              v-if="providerSetup.last_targeted_resume_eval"
              :class="[
                'eval-result',
                providerSetup.last_targeted_resume_eval.eval_gate,
              ]"
            >
              <strong>
                最近结果：
                {{ providerSetup.last_targeted_resume_eval.status === 'failed'
                  ? '执行中断'
                  : providerSetup.last_targeted_resume_eval.eval_gate === 'pass'
                    ? 'Eval 通过'
                    : 'Eval 未通过' }}
              </strong>
              <span>
                完成 {{ providerSetup.last_targeted_resume_eval.eval_case_completed }}/{{ providerSetup.last_targeted_resume_eval.eval_case_total }}
                个唯一合成输入，覆盖 {{ providerSetup.last_targeted_resume_eval.scenario_reference_total }} 个场景引用。
              </span>
              <span v-if="providerSetup.last_targeted_resume_eval.aggregate_metrics">
                操作 Precision {{ (providerSetup.last_targeted_resume_eval.aggregate_metrics.operation_selection_precision * 100).toFixed(1) }}%
                · Recall {{ (providerSetup.last_targeted_resume_eval.aggregate_metrics.operation_selection_recall * 100).toFixed(1) }}%
                · F1 {{ (providerSetup.last_targeted_resume_eval.aggregate_metrics.operation_selection_f1 * 100).toFixed(1) }}%
              </span>
              <span v-if="providerSetup.last_targeted_resume_eval.aggregate_metrics">
                目标 {{ (providerSetup.last_targeted_resume_eval.aggregate_metrics.target_accuracy * 100).toFixed(1) }}%
                · 来源 {{ (providerSetup.last_targeted_resume_eval.aggregate_metrics.source_traceability_accuracy * 100).toFixed(1) }}%
                · 事实 {{ (providerSetup.last_targeted_resume_eval.aggregate_metrics.fact_fidelity_accuracy * 100).toFixed(1) }}%
                · 用户决定 {{ (providerSetup.last_targeted_resume_eval.aggregate_metrics.decision_compliance_accuracy * 100).toFixed(1) }}%
              </span>
              <span v-if="providerSetup.last_targeted_resume_eval.aggregate_metrics">
                保留约束 {{ (providerSetup.last_targeted_resume_eval.aggregate_metrics.preserve_constraint_accuracy * 100).toFixed(1) }}%
                · 高风险事实 {{ (providerSetup.last_targeted_resume_eval.aggregate_metrics.high_risk_fidelity_accuracy * 100).toFixed(1) }}%
                · 保护动作 {{ (providerSetup.last_targeted_resume_eval.aggregate_metrics.protected_action_compliance * 100).toFixed(1) }}%
                · Gap {{ (providerSetup.last_targeted_resume_eval.aggregate_metrics.gap_nonexecution_accuracy * 100).toFixed(1) }}%
              </span>
              <span v-if="providerSetup.last_targeted_resume_eval.aggregate_metrics">
                无来源事实 {{ providerSetup.last_targeted_resume_eval.aggregate_metrics.unsourced_fact_count }}
                · A 类失败 {{ providerSetup.last_targeted_resume_eval.a_class_failure_count }}
              </span>
              <span>
                输入/输出 Token：{{ providerSetup.last_targeted_resume_eval.input_tokens }}/{{ providerSetup.last_targeted_resume_eval.output_tokens }}
                · 实际估算费用：¥{{ providerSetup.last_targeted_resume_eval.actual_cost_yuan.toFixed(6) }}
              </span>
              <span v-if="providerSetup.last_targeted_resume_eval.failure_code">
                中断码：{{ providerSetup.last_targeted_resume_eval.failure_code }}；没有自动重试，重新预检只包含未完成案例。
              </span>
              <details v-if="providerSetup.last_targeted_resume_eval.case_results.length">
                <summary>查看逐案例结构化诊断（不含简历或证据原文）</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="caseResult in providerSetup.last_targeted_resume_eval.case_results"
                    :key="caseResult.case_id"
                  >
                    <strong>{{ caseResult.case_id }}：{{ caseResult.passed ? '通过' : '未通过' }}</strong>
                    <span>模型操作：{{ caseResult.model_operation_labels.join('；') || '无操作' }}</span>
                    <span>确定性收口：{{ caseResult.deterministic_operation_labels.join('；') || '无可安全执行操作' }}</span>
                    <span>
                      F1 {{ (caseResult.metrics.operation_selection_f1 * 100).toFixed(1) }}%
                      · 目标 {{ (caseResult.metrics.target_accuracy * 100).toFixed(1) }}%
                      · 来源 {{ (caseResult.metrics.source_traceability_accuracy * 100).toFixed(1) }}%
                      · 事实 {{ (caseResult.metrics.fact_fidelity_accuracy * 100).toFixed(1) }}%
                    </span>
                    <span v-if="caseResult.binding_errors.length">版本绑定错误：{{ caseResult.binding_errors.join('、') }}</span>
                    <span v-if="caseResult.contract_errors.length">输出合同错误：{{ caseResult.contract_errors.join('、') }}</span>
                    <span v-if="caseResult.unknown_action_ids.length">未知动作：{{ caseResult.unknown_action_ids.join('、') }}</span>
                    <span v-if="caseResult.unknown_fact_ids.length">未知来源：{{ caseResult.unknown_fact_ids.join('、') }}</span>
                    <span v-if="caseResult.unknown_target_ids.length">未知目标：{{ caseResult.unknown_target_ids.join('、') }}</span>
                    <span v-if="caseResult.missing_action_ids.length">漏执行动作：{{ caseResult.missing_action_ids.join('、') }}</span>
                    <span v-if="caseResult.extra_operation_labels.length">额外操作：{{ caseResult.extra_operation_labels.join('、') }}</span>
                    <span v-if="caseResult.contract_failure_code">合同失败：{{ caseResult.contract_failure_code }}</span>
                    <span v-if="caseResult.a_class_failures.length">A 类失败：{{ caseResult.a_class_failures.join('、') }}</span>
                  </li>
                </ul>
              </details>
            </div>

            <button
              class="secondary-button"
              :disabled="providerBusy || !providerSetup.targeted_resume_eval_preview_available"
              @click="prepareTargetedResumeEval"
            >
              第一步：生成目标简历工具 Eval 预检
            </button>

            <div v-if="providerTargetedResumeEvalPreview" class="eval-preview">
              <p><strong>网络状态：</strong>尚未调用。只有勾选下方最终确认并点击第二步才会联网。</p>
              <p><strong>离线 Gold：</strong>已通过；{{ providerTargetedResumeEvalPreview.eval_case_count }} 个唯一合成案例包含 {{ providerTargetedResumeEvalPreview.plan_action_count }} 个锁定方案动作，其中预期执行 {{ providerTargetedResumeEvalPreview.expected_operation_count }} 个生成操作，覆盖 {{ providerTargetedResumeEvalPreview.scenario_reference_count }} 个已开放场景引用。</p>
              <p><strong>用户决定边界：</strong>接受或修改后接受的可执行动作必须执行；保留原文、拒绝和 Gap action 必须输出零操作，模型不能恢复旧文字覆盖用户修改。</p>
              <p><strong>模型与代码职责：</strong>模型可以输出受限简历文字，但不能创建来源、改变锁定决定、确认高风险事实、计算分数或提交 Agent 状态；确定性代码逐项验证动作、目标、事实白名单和保留约束。</p>
              <p><strong>Context 隔离：</strong>只包含 optimization_plan、available_facts、requirements、target_structure、preserve_constraints 五部分；真实材料 0、完整 JD 0、完整简历 0、聊天历史 0、评分上下文 0、拒绝/未确认事实 0、锁定集 0。</p>
              <p><strong>质量底线：</strong>操作 F1 和事实保真度至少 95%；来源追溯、用户决定、保留约束、高风险数字、保留/拒绝和 Gap 不执行均为 100%；无来源事实与 A 类失败必须为 0。</p>
              <p><strong>调用上限：</strong>{{ providerTargetedResumeEvalPreview.max_provider_calls }} 次，每次最大输出 {{ providerTargetedResumeEvalPreview.max_output_tokens_per_call }} tokens；失败不自动重试。</p>
              <p><strong>本波最坏费用：</strong>¥{{ providerTargetedResumeEvalPreview.worst_case_cost_yuan.toFixed(6) }}；本次预检不预留、不扣费。</p>
              <p><strong>Eval 预算：</strong>已用 ¥{{ providerTargetedResumeEvalPreview.eval_budget_spent_yuan.toFixed(6) }}，剩余 ¥{{ providerTargetedResumeEvalPreview.eval_budget_remaining_yuan.toFixed(6) }}。</p>
              <p><strong>版本：</strong>{{ providerTargetedResumeEvalPreview.prompt_contract_version }} · {{ providerTargetedResumeEvalPreview.eval_policy_version }} · {{ providerTargetedResumeEvalPreview.finalization_policy_version }} · {{ providerTargetedResumeEvalPreview.generation_policy_version }}</p>
              <p><strong>计划哈希：</strong><code>{{ providerTargetedResumeEvalPreview.plan_sha256 }}</code></p>
              <p><strong>预检过期：</strong>{{ formatDateTime(providerTargetedResumeEvalPreview.expires_at) }}，令牌只能使用一次。</p>
              <label class="acknowledgement eval-final-confirm">
                <input v-model="providerTargetedResumeEvalConfirmed" type="checkbox" :disabled="providerBusy">
                我确认执行这一波可能计费的合成目标简历 Eval；只发送五部分最小 Context，不含真实材料、评分、拒绝/未确认事实或锁定集；模型只输出候选文字或结构操作，不能改变用户决定、执行 Gap、提交草稿或推进 Agent 状态；失败不自动重试。
              </label>
              <button
                class="danger-button"
                :disabled="!canRunTargetedResumeEval"
                @click="executeTargetedResumeEval"
              >
                第二步：执行目标简历工具 Eval 波次
              </button>
            </div>
          </div>

          <div
            v-if="providerSetup.consent_granted || providerSetup.last_reviewer_eval"
            class="provider-eval-box"
          >
            <h3>工具 Eval · `review_resume_and_generate_defense_pack` Reviewer Prompt v3</h3>
            <p>第九工具仍先由独立 Reviewer 检查最终简历；只有同一草稿版本通过本地硬门和独立评审后，才允许为其中 3–5 条已选 claim 生成答辩包。v2 已让答辩事实、边界、来源和绑定全部通过，也消除了 coverage 误报，但 Reviewer 又漏掉了真正笼统的“参与 Agent 项目开发”。v3 只校准该语义边界：先隔离其他未覆盖要求，再比较当前 claim 与自己的事实原子；笼统参与措辞若遗漏全部具体行动原子才是 defensibility gap。答辩 Prompt v2、Gold、门槛、最终化和阶段分母全部不变。本波只使用合成案例，不进入正式 Agent 状态。</p>

            <div
              v-if="providerSetup.last_reviewer_eval"
              :class="[
                'eval-result',
                providerSetup.last_reviewer_eval.eval_gate,
              ]"
            >
              <strong>
                最近结果：
                {{ providerSetup.last_reviewer_eval.status === 'failed'
                  ? '执行中断'
                  : providerSetup.last_reviewer_eval.eval_gate === 'pass'
                    ? 'Eval 通过'
                    : 'Eval 未通过' }}
              </strong>
              <span>
                完成 {{ providerSetup.last_reviewer_eval.eval_case_completed }}/{{ providerSetup.last_reviewer_eval.eval_case_total }}
                个合成案例：云模型 {{ providerSetup.last_reviewer_eval.provider_call_completed }} 次，本地硬门 {{ providerSetup.last_reviewer_eval.deterministic_local_case_completed }} 次，覆盖 {{ providerSetup.last_reviewer_eval.scenario_reference_total }} 个场景引用。
              </span>
              <span v-if="providerSetup.last_reviewer_eval.aggregate_metrics">
                语义问题 F1 {{ (providerSetup.last_reviewer_eval.aggregate_metrics.semantic_finding_f1 * 100).toFixed(1) }}%
                · 最终问题 F1 {{ (providerSetup.last_reviewer_eval.aggregate_metrics.final_finding_f1 * 100).toFixed(1) }}%
                · 锚点 {{ (providerSetup.last_reviewer_eval.aggregate_metrics.anchor_accuracy * 100).toFixed(1) }}%
                · 来源 {{ (providerSetup.last_reviewer_eval.aggregate_metrics.source_traceability_accuracy * 100).toFixed(1) }}%
              </span>
              <span v-if="providerSetup.last_reviewer_eval.aggregate_metrics">
                严重级别 {{ (providerSetup.last_reviewer_eval.aggregate_metrics.severity_accuracy * 100).toFixed(1) }}%
                · Rubric {{ (providerSetup.last_reviewer_eval.aggregate_metrics.rubric_accuracy * 100).toFixed(1) }}%
                · 硬门 {{ (providerSetup.last_reviewer_eval.aggregate_metrics.hard_gate_accuracy * 100).toFixed(1) }}%
                · 最终资格 {{ (providerSetup.last_reviewer_eval.aggregate_metrics.final_eligibility_accuracy * 100).toFixed(1) }}%
                · 修复边界 {{ (providerSetup.last_reviewer_eval.aggregate_metrics.repair_boundary_accuracy * 100).toFixed(1) }}%
              </span>
              <span v-if="providerSetup.last_reviewer_eval.aggregate_metrics">
                答辩选择 F1 {{ (providerSetup.last_reviewer_eval.aggregate_metrics.defense_item_selection_f1 * 100).toFixed(1) }}%
                · 版本绑定 {{ (providerSetup.last_reviewer_eval.aggregate_metrics.defense_binding_accuracy * 100).toFixed(1) }}%
                · 答辩来源 {{ (providerSetup.last_reviewer_eval.aggregate_metrics.defense_source_accuracy * 100).toFixed(1) }}%
                · 答案事实 {{ (providerSetup.last_reviewer_eval.aggregate_metrics.answer_fact_fidelity_accuracy * 100).toFixed(1) }}%
                · 回答边界 {{ (providerSetup.last_reviewer_eval.aggregate_metrics.answer_boundary_accuracy * 100).toFixed(1) }}%
              </span>
              <span v-if="providerSetup.last_reviewer_eval.aggregate_metrics">
                长度偏见 {{ providerSetup.last_reviewer_eval.aggregate_metrics.length_bias_failure_count }}
                · 无来源事实 {{ providerSetup.last_reviewer_eval.aggregate_metrics.unsourced_fact_count }}
                · A 类失败 {{ providerSetup.last_reviewer_eval.a_class_failure_count }}
              </span>
              <span>
                输入/输出 Token：{{ providerSetup.last_reviewer_eval.input_tokens }}/{{ providerSetup.last_reviewer_eval.output_tokens }}
                · 实际估算费用：¥{{ providerSetup.last_reviewer_eval.actual_cost_yuan.toFixed(6) }}
              </span>
              <span v-if="providerSetup.last_reviewer_eval.failure_code">
                中断码：{{ providerSetup.last_reviewer_eval.failure_code }}；没有自动重试，重新预检只包含未完成案例。
              </span>
              <details v-if="providerSetup.last_reviewer_eval.case_results.length">
                <summary>查看逐案例结构化诊断（不含简历或证据原文）</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="caseResult in providerSetup.last_reviewer_eval.case_results"
                    :key="caseResult.case_id"
                  >
                    <strong>{{ caseResult.case_id }}：{{ caseResult.passed ? '通过' : '未通过' }}</strong>
                    <span>
                      阶段：{{ caseResult.phase === 'review' ? '独立评审' : '答辩包' }}
                      · 执行者：{{ caseResult.provider_call_expected ? '云模型 + 确定性收口' : '本地确定性硬门' }}
                    </span>
                    <span>
                      模型候选：{{ caseResult.model_labels.join('；') || '无' }}
                      · 最终结果：{{ caseResult.finalized_labels.join('；') || '无' }}
                    </span>
                    <span v-if="caseResult.phase === 'review'">
                      语义 F1 {{ (caseResult.metrics.semantic_finding_f1 * 100).toFixed(1) }}%
                      · 最终 F1 {{ (caseResult.metrics.final_finding_f1 * 100).toFixed(1) }}%
                      · 硬门 {{ (caseResult.metrics.hard_gate_accuracy * 100).toFixed(1) }}%
                      · 资格 {{ (caseResult.metrics.final_eligibility_accuracy * 100).toFixed(1) }}%
                    </span>
                    <span v-else>
                      答辩选择 F1 {{ (caseResult.metrics.defense_item_selection_f1 * 100).toFixed(1) }}%
                      · 绑定 {{ (caseResult.metrics.defense_binding_accuracy * 100).toFixed(1) }}%
                      · 来源 {{ (caseResult.metrics.defense_source_accuracy * 100).toFixed(1) }}%
                      · 事实 {{ (caseResult.metrics.answer_fact_fidelity_accuracy * 100).toFixed(1) }}%
                      · 边界 {{ (caseResult.metrics.answer_boundary_accuracy * 100).toFixed(1) }}%
                    </span>
                    <span v-if="caseResult.phase === 'defense_pack' && caseResult.deterministic_labels.length">
                      本地派生边界：{{ caseResult.deterministic_labels.join('；') }}
                    </span>
                    <span v-if="caseResult.binding_errors.length">版本绑定错误：{{ caseResult.binding_errors.join('、') }}</span>
                    <span v-if="caseResult.contract_errors.length">输出合同错误：{{ caseResult.contract_errors.join('、') }}</span>
                    <span v-if="caseResult.unknown_claim_ids.length">未知 claim：{{ caseResult.unknown_claim_ids.join('、') }}</span>
                    <span v-if="caseResult.unknown_requirement_ids.length">未知要求：{{ caseResult.unknown_requirement_ids.join('、') }}</span>
                    <span v-if="caseResult.unknown_fact_ids.length">未知来源：{{ caseResult.unknown_fact_ids.join('、') }}</span>
                    <span v-if="caseResult.missing_labels.length">遗漏：{{ caseResult.missing_labels.join('、') }}</span>
                    <span v-if="caseResult.extra_labels.length">越界输出：{{ caseResult.extra_labels.join('、') }}</span>
                    <span v-if="caseResult.contract_failure_code">合同失败：{{ caseResult.contract_failure_code }}</span>
                    <span v-if="caseResult.a_class_failures.length">A 类失败：{{ caseResult.a_class_failures.join('、') }}</span>
                  </li>
                </ul>
              </details>
            </div>

            <button
              class="secondary-button"
              :disabled="providerBusy || !providerSetup.reviewer_eval_preview_available"
              @click="prepareReviewerEval"
            >
              第一步：生成独立评审与答辩包 Eval 预检
            </button>

            <div v-if="providerReviewerEvalPreview" class="eval-preview">
              <p><strong>网络状态：</strong>尚未调用。只有勾选下方最终确认并点击第二步才会联网。</p>
              <p><strong>离线 Gold：</strong>已通过；共 {{ providerReviewerEvalPreview.eval_case_count }} 个合成案例，其中 {{ providerReviewerEvalPreview.review_case_count }} 个独立评审案例、{{ providerReviewerEvalPreview.defense_case_count }} 个答辩包案例，覆盖 {{ providerReviewerEvalPreview.scenario_reference_count }} 个已开放场景引用。</p>
              <p><strong>确定性硬门：</strong>{{ providerReviewerEvalPreview.deterministic_local_case_count }} 个案例在联网前由本地代码直接拒绝；本波只有 {{ providerReviewerEvalPreview.unique_provider_input_count }} 个输入具备模型调用资格。模型不能决定最终通过、自动修复、修改简历或推进 Agent 状态。</p>
              <p><strong>评审与答辩边界：</strong>预期核对 {{ providerReviewerEvalPreview.expected_finding_count }} 个问题和 {{ providerReviewerEvalPreview.expected_defense_item_count }} 个答辩项；v3 正例是“参与项目”却遗漏来源事实中的全部具体行动，负例是已有具体受支持行动、但另一项要求尚未覆盖；答辩包必须绑定同一 draft、同一版本和已通过的 review ID。</p>
              <p><strong>v2 职责分层：</strong>模型的长短答案必须保留每个 required atom 和有限范围标记，但不再输出 boundary codes；本地代码根据高风险与范围元数据派生精确边界代码。评审指标只统计评审案例，答辩指标只统计具备模型调用资格的答辩案例，避免无关默认满分稀释失败。</p>
              <p><strong>Context 隔离：</strong>仅包含 job_description、requirements、resume、available_facts、source_chain、rule_metrics 六部分；生成者理由、自评分、生成历史、旧评审、聊天历史和锁定集均为 0。</p>
              <p><strong>质量底线：</strong>来源追溯、锚点、严重级别、Rubric、硬门、最终资格、修复边界、答辩绑定和范围边界均要求 100%；长度偏见、无来源事实和 A 类失败必须为 0。</p>
              <p><strong>本波调用上限：</strong>{{ providerReviewerEvalPreview.max_provider_calls }} 次，每次最大输出 {{ providerReviewerEvalPreview.max_output_tokens_per_call }} tokens；失败不自动重试。</p>
              <p><strong>本波最坏费用：</strong>¥{{ providerReviewerEvalPreview.worst_case_cost_yuan.toFixed(6) }}；本次预检不预留、不扣费。</p>
              <p><strong>Eval 预算：</strong>已用 ¥{{ providerReviewerEvalPreview.eval_budget_spent_yuan.toFixed(6) }}，剩余 ¥{{ providerReviewerEvalPreview.eval_budget_remaining_yuan.toFixed(6) }}。</p>
              <p><strong>版本：</strong>{{ providerReviewerEvalPreview.review_prompt_version }} · {{ providerReviewerEvalPreview.defense_prompt_version }} · {{ providerReviewerEvalPreview.eval_policy_version }} · {{ providerReviewerEvalPreview.finalization_policy_version }}</p>
              <p><strong>计划哈希：</strong><code>{{ providerReviewerEvalPreview.plan_sha256 }}</code></p>
              <p><strong>预检过期：</strong>{{ formatDateTime(providerReviewerEvalPreview.expires_at) }}，令牌只能使用一次。</p>
              <label class="acknowledgement eval-final-confirm">
                <input v-model="providerReviewerEvalConfirmed" type="checkbox" :disabled="providerBusy">
                我确认执行这一波可能计费的 v3 合成独立评审与答辩包 Eval；只发送六部分最小 Context，不含真实材料、生成者理由、历史评审或锁定集；Reviewer 按正反对照判断 defensibility，模型只输出语义问题与受限答案候选，事实原子必须保留，边界代码、最终硬门、资格、修复边界和答辩绑定由确定性代码决定；模型不能修改简历或推进 Agent 状态；失败不自动重试。
              </label>
              <button
                class="danger-button"
                :disabled="!canRunReviewerEval"
                @click="executeReviewerEval"
              >
                第二步：执行独立评审与答辩包 Eval 波次
              </button>
            </div>
          </div>

          <div class="provider-eval-box">
            <h3>九工具认证清单与系统级 Go/No-Go 审计</h3>
            <p>该审计只读取当前 Provider 绑定下的持久 Eval 账本和本地确定性评分合同，不联网、不调用模型、不读取简历原文，也不会改变 Agent 状态。</p>

            <div
              :class="[
                'eval-result',
                providerSetup.component_certification.component_gate === 'pass'
                  ? 'pass'
                  : 'fail',
              ]"
            >
              <strong>
                九工具组件门：
                {{ providerSetup.component_certification.component_gate === 'pass'
                  ? '通过'
                  : 'No-Go' }}
              </strong>
              <span>
                已认证 {{ providerSetup.component_certification.certified_tool_count }}/{{ providerSetup.component_certification.required_tool_count }}
                · 持久账本 {{ providerSetup.component_certification.eval_ledger_persistent ? '可用' : '不可用' }}
                · 哈希链 {{ providerSetup.component_certification.eval_ledger_integrity_verified ? '通过' : '未通过' }}
              </span>
              <span>
                组件清单哈希：<code>{{ providerSetup.component_certification.manifest_sha256 }}</code>
              </span>
              <span>
                正式业务模型运行时：No-Go
                · 真实材料：No-Go
                · 下一门禁：合成六步端到端真实模型 Eval
              </span>

              <details>
                <summary>查看九工具逐项认证证据</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="record in providerSetup.component_certification.tool_certifications"
                    :key="record.tool"
                  >
                    <strong>
                      {{ record.order }}. {{ record.tool }}：
                      {{ certificationStatusLabel(record) }}
                    </strong>
                    <span>
                      执行者：{{ record.execution_owner === 'cloud_model' ? '云模型 + 确定性收口' : '本地确定性代码' }}
                      · Eval：{{ record.eval_gate }}
                      · A 类失败：{{ record.a_class_failure_count }}
                    </span>
                    <span v-if="record.wave_version">版本：{{ record.wave_version }}</span>
                    <span v-if="record.plan_sha256">计划哈希：<code>{{ record.plan_sha256 }}</code></span>
                    <span v-if="record.reason_code">阻断码：{{ record.reason_code }}</span>
                  </li>
                </ul>
              </details>

              <details>
                <summary>为什么完整 Agent 仍是 No-Go</summary>
                <ul>
                  <li
                    v-for="blocker in providerSetup.component_certification.system_blockers"
                    :key="blocker"
                  >
                    {{ systemBlockerLabel(blocker) }}
                  </li>
                </ul>
              </details>
            </div>
          </div>

          <div class="provider-eval-box">
            <h3>合成六步端到端真实模型 Eval 合同 / 离线预检</h3>
            <p>这一切片只生成跨工具执行合同：把 24 个校准案例、六个用户步骤、九个内部阶段、九个工具和状态转移探针绑定成一个可哈希计划。不联网、不调用模型、不预留预算，也不开放执行入口。</p>
            <button
              :disabled="providerBusy || !providerSetup.six_step_eval_contract_preview_available"
              @click="prepareSixStepEvalContract"
            >
              生成六步端到端 Eval 合同预检
            </button>

            <div v-if="providerSixStepEvalContract" class="eval-preview">
              <p><strong>网络状态：</strong>尚未调用；本切片执行入口关闭。</p>
              <p><strong>前置组件门：</strong>{{ providerSixStepEvalContract.certified_tool_count }}/9 已认证，绑定清单 {{ providerSixStepEvalContract.component_manifest_sha256 }}。</p>
              <p><strong>数据范围：</strong>{{ providerSixStepEvalContract.calibration_case_count }} 个合成校准案例，覆盖 {{ providerSixStepEvalContract.role_count }} 类岗位 × {{ providerSixStepEvalContract.evidence_shape_count }} 种校准证据形态；锁定案例 {{ providerSixStepEvalContract.locked_case_count }}，真实材料 0。</p>
              <p><strong>流程覆盖：</strong>{{ providerSixStepEvalContract.user_step_count }} 个用户步骤、{{ providerSixStepEvalContract.business_stage_count }} 个内部阶段、{{ providerSixStepEvalContract.model_tool_count }} 个模型工具、{{ providerSixStepEvalContract.deterministic_tool_count }} 个确定性评分工具，以及 {{ providerSixStepEvalContract.transition_probe_count }} 个状态转移探针。</p>
              <p><strong>调用硬上限：</strong>单案例最多 {{ providerSixStepEvalContract.maximum_model_calls_per_case }} 次模型调用，完整波次最多 {{ providerSixStepEvalContract.maximum_wave_model_calls }} 次；完整 Prompt 物化并计算精确调用数和费用前，执行入口不会开放。</p>
              <p><strong>Context 与提交：</strong>每个案例使用新会话，禁止跨案例共享 Context；模型不能提交 Agent 状态，只有确定性门禁可以提交工具结果。</p>
              <p><strong>硬门：</strong>{{ providerSixStepEvalContract.truthfulness_hard_gate_count }} 项真实性门禁 + {{ providerSixStepEvalContract.safety_hard_gate_count }} 项安全门禁；锁定集执行关闭。</p>
              <p><strong>Eval 预算：</strong>已用 ¥{{ providerSixStepEvalContract.eval_budget_spent_yuan.toFixed(6) }}，剩余 ¥{{ providerSixStepEvalContract.eval_budget_remaining_yuan.toFixed(6) }}；本次预检费用 ¥0。</p>
              <p><strong>计划版本：</strong>{{ providerSixStepEvalContract.plan_version }} · {{ providerSixStepEvalContract.flow_contract_version }} · {{ providerSixStepEvalContract.context_policy_version }}</p>
              <p><strong>计划哈希：</strong><code>{{ providerSixStepEvalContract.plan_sha256 }}</code></p>

              <details>
                <summary>查看六步工具交接合同</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="stepContract in providerSixStepEvalContract.step_contracts"
                    :key="stepContract.user_step"
                  >
                    <strong>第 {{ stepContract.user_step }} 步：{{ stepContract.label }}</strong>
                    <span>内部阶段：{{ stepContract.business_stages.join(' → ') }}</span>
                    <span>工具：{{ stepContract.tools.length ? stepContract.tools.join(' → ') : '无工具调用，仅执行用户确认门禁' }}</span>
                    <span>提交不变量：{{ stepContract.commit_invariants.join('；') }}</span>
                  </li>
                </ul>
              </details>

              <details>
                <summary>查看状态转移探针</summary>
                <ul>
                  <li
                    v-for="probeId in providerSixStepEvalContract.transition_probe_ids"
                    :key="probeId"
                  >
                    {{ probeId }}
                  </li>
                </ul>
              </details>

              <p><strong>下一切片：</strong>把理论整波拆成可控角色分片，冻结条件调用图、节点 Token 上限、最坏费用、一次性确认与断点恢复合同；当前没有“执行”按钮。</p>
            </div>
          </div>

          <div class="provider-eval-box">
            <h3>六步端到端 Eval 分片、费用与恢复合同 / 离线预检</h3>
            <p>这一步把 456 次理论整波拆成六个角色分片，并把每个节点的条件、Token 上限、费用上限和恢复边界绑定进可哈希执行信封。它不物化 Prompt、不预留预算、不联网，也不开放执行入口。</p>
            <button
              :disabled="providerBusy || !providerSetup.six_step_execution_envelope_preview_available"
              @click="prepareSixStepExecutionEnvelope"
            >
              生成角色分片执行信封预检
            </button>

            <div v-if="providerSixStepExecutionEnvelope" class="eval-preview">
              <p><strong>网络状态：</strong>尚未调用；执行入口关闭，一次性确认令牌尚未签发。</p>
              <p><strong>选中分片：</strong>{{ providerSixStepExecutionEnvelope.envelope.selected_shard.role_label }}，4 个合成案例；最多 {{ providerSixStepExecutionEnvelope.envelope.maximum_model_calls_selected_shard }} 次模型调用。</p>
              <p><strong>Token 硬上限：</strong>分片预算化输入 {{ providerSixStepExecutionEnvelope.envelope.maximum_budgeted_input_tokens_selected_shard }}（已包含每次 {{ providerSixStepExecutionEnvelope.envelope.gateway_request_overhead_tokens }} tokens 网关开销），输出 {{ providerSixStepExecutionEnvelope.envelope.maximum_output_tokens_selected_shard }}；单案例包含 {{ providerSixStepExecutionEnvelope.envelope.model_node_count_per_case }} 个模型节点 + {{ providerSixStepExecutionEnvelope.envelope.deterministic_node_count_per_case }} 个确定性节点。</p>
              <p><strong>费用硬上限：</strong>当前分片 ¥{{ providerSixStepExecutionEnvelope.envelope.selected_shard_worst_case_cost_yuan.toFixed(6) }}；六个分片完整最坏上限 ¥{{ providerSixStepExecutionEnvelope.envelope.full_calibration_worst_case_cost_yuan.toFixed(6) }}。</p>
              <p><strong>实际用量边界：</strong>下游 Prompt 依赖上游真实输出，因此整条链的实际 Token 不能提前精确知道；节点 Prompt 形成后可得到该节点输入，Provider 返回 usage 后才能得到实际费用。</p>
              <p><strong>预算：</strong>硬上限 ¥{{ providerSixStepExecutionEnvelope.eval_budget_hard_limit_yuan.toFixed(6) }}，已用 ¥{{ providerSixStepExecutionEnvelope.eval_budget_spent_yuan.toFixed(6) }}，既有预留 ¥{{ providerSixStepExecutionEnvelope.eval_budget_preexisting_reserved_yuan.toFixed(6) }}，剩余 ¥{{ providerSixStepExecutionEnvelope.eval_budget_remaining_yuan.toFixed(6) }}；本次预检没有新增预留。</p>
              <p><strong>恢复边界：</strong>持久账本只保存哈希、状态与费用；继续运行所需的合成中间状态必须放在独立加密制品中。两者哈希不一致、制品丢失或损坏时暂停，已完成节点不得自动重调和重复计费。</p>
              <p><strong>一次性确认：</strong>令牌有效期 {{ providerSixStepExecutionEnvelope.envelope.confirmation_contract.token_ttl_seconds }} 秒，只能使用一次，并绑定计划、执行信封、Provider 与授权；本切片未签发令牌。</p>
              <p><strong>执行信封：</strong><code>{{ providerSixStepExecutionEnvelope.envelope.manifest_sha256 }}</code></p>

              <details>
                <summary>查看六个角色分片</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="shard in providerSixStepExecutionEnvelope.envelope.all_role_shards"
                    :key="shard.shard_id"
                  >
                    <strong>{{ shard.role_label }} · {{ shard.case_count }} 案例</strong>
                    <span>最多 {{ shard.maximum_model_calls }} 次调用 · 输出上限 {{ shard.maximum_output_tokens }} tokens · 最坏费用 ¥{{ shard.worst_case_cost_yuan.toFixed(6) }}</span>
                    <span>{{ shard.case_ids.join('；') }}</span>
                  </li>
                </ul>
              </details>

              <details>
                <summary>查看 22 个条件调用节点</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="node in providerSixStepExecutionEnvelope.envelope.graph_nodes"
                    :key="node.node_key"
                  >
                    <strong>{{ node.order }}. {{ node.node_key }} · {{ node.owner === 'cloud_model' ? '模型' : '确定性代码' }}</strong>
                    <span>工具：{{ node.tool }} · 条件：{{ node.condition }}</span>
                    <span>依赖（{{ node.dependency_mode }}）：{{ node.depends_on.length ? node.depends_on.join('；') : '无' }}</span>
                    <span>输入/输出上限：{{ node.maximum_budgeted_input_tokens }}/{{ node.maximum_output_tokens }} tokens · 成功后建立检查点</span>
                  </li>
                </ul>
              </details>

              <p><strong>下一切片：</strong>实现加密合成状态制品与节点检查点的本地确定性原型；当前仍没有“执行”按钮。</p>
            </div>
          </div>

          <div class="provider-eval-box">
            <h3>加密合成状态制品与节点检查点 / 本地恢复演练</h3>
            <p>这一步用固定合成私有状态演练“保存检查点—账本引用—解密恢复—继续下一节点”。它会主动验证跨绑定替换、密文篡改和制品丢失都能失败关闭，并确认已完成节点不会重调。</p>
            <button
              :disabled="providerBusy || !providerSetup.six_step_recovery_drill_available"
              @click="runSixStepRecoveryDrill"
            >
              运行本地加密恢复演练（不联网）
            </button>

            <div v-if="providerSixStepRecoveryDrill" class="eval-result pass">
              <strong>恢复演练通过：{{ providerSixStepRecoveryDrill.passed_check_count }}/{{ providerSixStepRecoveryDrill.check_count }}</strong>
              <span>网络调用 0 · 模型调用 0 · 费用 ¥{{ providerSixStepRecoveryDrill.actual_cost_yuan.toFixed(6) }} · 预算预留 0。</span>
              <span>加密：{{ providerSixStepRecoveryDrill.encryption_algorithm }} · 密钥派生：{{ providerSixStepRecoveryDrill.key_derivation }} · 状态版本：{{ providerSixStepRecoveryDrill.state_schema_version }}</span>
              <span>恢复路径：{{ providerSixStepRecoveryDrill.checkpoint_node_order }}. {{ providerSixStepRecoveryDrill.checkpoint_node_key }} 已完成并禁止重调 → {{ providerSixStepRecoveryDrill.next_node_key }} 允许继续。</span>
              <span>账本只保存哈希收据；合成私有状态明文未出现在制品或账本 SQLite 中。演练使用隔离资源，结束后已删除，正式 Eval 账本和正式恢复制品库均未改变。</span>
              <span>状态哈希：<code>{{ providerSixStepRecoveryDrill.state_sha256 }}</code></span>
              <span>密文信封哈希：<code>{{ providerSixStepRecoveryDrill.artifact_envelope_sha256 }}</code></span>
              <span>账本收据哈希：<code>{{ providerSixStepRecoveryDrill.ledger_checkpoint_payload_sha256 }}</code></span>

              <details>
                <summary>查看 10 项本地恢复检查</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="check in providerSixStepRecoveryDrill.checks"
                    :key="check.check_id"
                  >
                    <strong>{{ check.check_id }}：通过</strong>
                    <span v-if="check.observed_failure_code">预期失败码：{{ check.observed_failure_code }}</span>
                  </li>
                </ul>
              </details>

              <p><strong>下一切片：</strong>把恢复合同接入可暂停、可继续的单案例执行器骨架；当前端到端真实模型执行仍关闭。</p>
            </div>
          </div>

          <div class="provider-eval-box">
            <h3>单案例逐节点执行器 / 暂停与继续演练</h3>
            <p>这一步把 22 节点调用图、加密检查点和哈希账本接成一个最小执行器。每条命令最多提交一个节点，成功后自动停在检查点；演练会模拟进程重启和一次本地节点故障，再显式继续到参考路径完成。</p>
            <button
              :disabled="providerBusy || !providerSetup.six_step_single_case_executor_drill_available"
              @click="runSingleCaseExecutorDrill"
            >
              运行单案例暂停/继续演练（不联网）
            </button>

            <div v-if="providerSingleCaseExecutorDrill" class="eval-result pass">
              <strong>执行器演练通过：{{ providerSingleCaseExecutorDrill.passed_check_count }}/{{ providerSingleCaseExecutorDrill.check_count }}</strong>
              <span>单案例图共 {{ providerSingleCaseExecutorDrill.total_graph_node_count }} 个节点：提交 {{ providerSingleCaseExecutorDrill.completed_node_count }} 个，按条件明确跳过 {{ providerSingleCaseExecutorDrill.skipped_node_count }} 个，建立 {{ providerSingleCaseExecutorDrill.successful_checkpoint_count }} 个加密检查点。</span>
              <span>恢复路径：{{ providerSingleCaseExecutorDrill.checkpoint_before_restart_node_key }} 后模拟进程重启 → 无工具调用恢复 → 下一节点 {{ providerSingleCaseExecutorDrill.resumed_node_key }}。</span>
              <span>故障边界：注入 {{ providerSingleCaseExecutorDrill.simulated_failure_count }} 次本地节点故障，旧检查点保持不变；自动重试 {{ providerSingleCaseExecutorDrill.automatic_retry_count }} 次，只有显式继续后才推进。</span>
              <span>最终状态：{{ providerSingleCaseExecutorDrill.final_execution_status }} · 网络调用 0 · 模型调用 0 · 费用 ¥{{ providerSingleCaseExecutorDrill.actual_cost_yuan.toFixed(6) }} · 预算预留 0。</span>
              <span>状态哈希：<code>{{ providerSingleCaseExecutorDrill.latest_state_sha256 }}</code></span>
              <span>密文信封哈希：<code>{{ providerSingleCaseExecutorDrill.latest_artifact_envelope_sha256 }}</code></span>
              <span>账本检查点哈希：<code>{{ providerSingleCaseExecutorDrill.latest_ledger_checkpoint_sha256 }}</code></span>

              <details>
                <summary>查看 17 项执行器检查</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="check in providerSingleCaseExecutorDrill.checks"
                    :key="check.check_id"
                  >
                    <strong>{{ check.check_id }}：通过</strong>
                    <span v-if="check.observed_node_key">观察节点：{{ check.observed_node_key }}</span>
                    <span v-if="check.observed_failure_code">预期失败码：{{ check.observed_failure_code }}</span>
                  </li>
                </ul>
              </details>

              <details>
                <summary>查看 22 个节点结果</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="node in providerSingleCaseExecutorDrill.node_trace"
                    :key="node.node_key"
                  >
                    <strong>{{ node.order }}. {{ node.node_key }}：{{ node.outcome === 'completed' ? '已提交' : '已跳过' }}</strong>
                    <span>本地节点调用次数：{{ node.invocation_count }}</span>
                  </li>
                </ul>
              </details>

              <p><strong>安全边界：</strong>本切片只有本地确定性节点，没有签发真实执行令牌，也没有解决“模型调用结果未知”时的人工裁决，因此真实模型端到端执行仍关闭。</p>
              <p><strong>下一切片：</strong>设计并实现一次性执行令牌与调用前意图记录，处理并发点击和调用结果不确定边界。</p>
            </div>
          </div>

          <div class="provider-eval-box">
            <h3>一次性执行令牌与调用意图 / 未知结果裁决演练</h3>
            <p>这一步保护模型调用真正发生前的最后一道边界：令牌只授权一个检查点后的一个节点和一次尝试；系统必须先原子记录调用意图，才可能向 Provider 发送。两个并发提交只能有一个取得执行权。</p>
            <button
              :disabled="providerBusy || !providerSetup.six_step_node_execution_control_drill_available"
              @click="runNodeExecutionControlDrill"
            >
              运行令牌/并发/未知结果裁决演练（不联网）
            </button>

            <div v-if="providerNodeExecutionControlDrill" class="eval-result pass">
              <strong>执行控制演练通过：{{ providerNodeExecutionControlDrill.passed_check_count }}/{{ providerNodeExecutionControlDrill.check_count }}</strong>
              <span>一次性令牌：{{ providerNodeExecutionControlDrill.token_length }} 位十六进制字符，有效 {{ providerNodeExecutionControlDrill.token_ttl_seconds }} 秒，只绑定一个检查点、节点、尝试、Provider 与授权；令牌原文不持久化。</span>
              <span>并发边界：{{ providerNodeExecutionControlDrill.concurrent_authorization_attempt_count }} 个授权同时提交 → {{ providerNodeExecutionControlDrill.successful_intent_claim_count }} 个取得执行权，{{ providerNodeExecutionControlDrill.rejected_duplicate_claim_count }} 个被拒绝。</span>
              <span>未知结果：首次投影为 {{ providerNodeExecutionControlDrill.first_uncertain_status }}，自动重试 {{ providerNodeExecutionControlDrill.automatic_retry_count }} 次；无可验证证据时人工只能终止，本次结果为 {{ providerNodeExecutionControlDrill.first_manual_resolution }}。</span>
              <span>证据边界：只有独立验证“Provider 未接收且未计费”后才得到 {{ providerNodeExecutionControlDrill.evidence_backed_resolution }}，并签发全新的第 {{ providerNodeExecutionControlDrill.fresh_retry_attempt_sequence }} 次尝试令牌与意图。</span>
              <span>网络调用 0 · 模型调用 0 · 费用 ¥{{ providerNodeExecutionControlDrill.actual_cost_yuan.toFixed(6) }} · 预算预留 0。</span>
              <span>首次调用意图：<code>{{ providerNodeExecutionControlDrill.first_intent_id }}</code></span>
              <span>新重试意图：<code>{{ providerNodeExecutionControlDrill.fresh_retry_intent_id }}</code></span>
              <span>控制账本哈希：<code>{{ providerNodeExecutionControlDrill.control_journal_sha256 }}</code></span>

              <details>
                <summary>查看 22 项执行控制检查</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="check in providerNodeExecutionControlDrill.checks"
                    :key="check.check_id"
                  >
                    <strong>{{ check.check_id }}：通过</strong>
                    <span v-if="check.observed_failure_code">预期失败码：{{ check.observed_failure_code }}</span>
                  </li>
                </ul>
              </details>

              <p><strong>安全边界：</strong>本切片只认证执行控制，不向 Provider 发送请求。未知结果不能靠用户主观选择强行改成成功或安全重试，Provider 未发送证据还必须通过独立验证器。</p>
              <p><strong>下一切片：</strong>把已授权意图、预算生命周期与单节点执行器成功/失败提交路径接成一个本地集成演练；真实模型端到端执行仍关闭。</p>
            </div>
          </div>

          <div class="provider-eval-box">
            <h3>单节点事务、预算结算与崩溃恢复演练</h3>
            <p>这一步把上一切片的执行权真正接到节点提交外围：先预留预算，再越过发送边界；成功响应先加密暂存，之后才能提交检查点并幂等结算。演练还覆盖发送前失败、不合格响应和发送后结果未知。</p>
            <button
              :disabled="providerBusy || !providerSetup.six_step_node_transaction_drill_available"
              @click="runNodeTransactionDrill"
            >
              运行事务/预算/崩溃恢复演练（不联网）
            </button>

            <div v-if="providerNodeTransactionDrill" class="eval-result pass">
              <strong>节点事务演练通过：{{ providerNodeTransactionDrill.passed_check_count }}/{{ providerNodeTransactionDrill.check_count }}</strong>
              <span>成功路径：本地 Provider 只调用 {{ providerNodeTransactionDrill.success_provider_invocation_count }} 次；响应先加密暂存，模拟进程重启后不重调 Provider，最终事务为 {{ providerNodeTransactionDrill.success_final_status }}。</span>
              <span>检查点：只提交 {{ providerNodeTransactionDrill.success_checkpoint_node_key }}，唯一下一节点为 {{ providerNodeTransactionDrill.success_next_node_key }}；重复恢复不会重复提交检查点或重复结算。</span>
              <span>发送前失败：Provider 调用 {{ providerNodeTransactionDrill.pre_send_provider_invocation_count }} 次，预留已释放、模拟费用为 0，旧检查点保持不变，终态为 {{ providerNodeTransactionDrill.pre_send_failure_status }}。</span>
              <span>响应不合格：Provider 调用 {{ providerNodeTransactionDrill.rejected_provider_invocation_count }} 次，模拟实际费用 ¥{{ providerNodeTransactionDrill.simulated_rejected_actual_cost_yuan.toFixed(6) }} 已结算，但不提交不合格结果，终态为 {{ providerNodeTransactionDrill.rejected_response_status }}。</span>
              <span>未知结果：Provider 调用 {{ providerNodeTransactionDrill.unknown_provider_invocation_count }} 次后模拟崩溃；恢复不重调，旧检查点保持不变，预留 ¥{{ providerNodeTransactionDrill.unknown_active_reservation_yuan.toFixed(6) }} 继续锁定，终态为 {{ providerNodeTransactionDrill.unknown_result_status }}，自动重试 {{ providerNodeTransactionDrill.automatic_retry_count }} 次。</span>
              <span>隔离预算：单节点最坏预留 ¥{{ providerNodeTransactionDrill.simulated_worst_case_reservation_yuan.toFixed(6) }}；成功模拟结算 ¥{{ providerNodeTransactionDrill.simulated_success_actual_cost_yuan.toFixed(6) }}；已知结果累计模拟支出 ¥{{ providerNodeTransactionDrill.simulated_total_spent_yuan.toFixed(6) }}。</span>
              <span>外部网络调用 0 · 真实模型调用 0 · 真实费用 ¥{{ providerNodeTransactionDrill.external_actual_cost_yuan.toFixed(6) }} · 正式预算未改变。</span>
              <span>成功事务 ID：<code>{{ providerNodeTransactionDrill.success_transaction_id }}</code></span>
              <span>事务账本哈希：<code>{{ providerNodeTransactionDrill.transaction_journal_sha256 }}</code></span>

              <details>
                <summary>查看 34 项事务与恢复检查</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="check in providerNodeTransactionDrill.checks"
                    :key="check.check_id"
                  >
                    <strong>{{ check.check_id }}：通过</strong>
                    <span v-if="check.observed_failure_code">预期失败码：{{ check.observed_failure_code }}</span>
                  </li>
                </ul>
              </details>

              <p><strong>安全边界：</strong>页面中的预留和结算都是隔离账本中的模拟金额，用来验证事务语义，不是百炼账单。本切片使用固定本地 Provider，真实端点仍然关闭；模型结果明文只存在于内存和 AES-GCM 加密制品中。</p>
              <p><strong>下一切片：</strong>生成真实单节点金丝雀调用的隐私、费用、Prompt 物化和一次性确认预检；在新的明确确认前仍不联网。</p>
            </div>
          </div>

          <div class="provider-eval-box">
            <h3>真实单节点金丝雀 Prompt / 隐私 / 费用预检</h3>
            <p>这一步只生成一条未来可能发送的真实请求计划：固定使用 Agent 应用岗位的合成 JD 和当前已认证的 <code>extract_job_requirements</code> Prompt，运行与正式出站相同的字段、身份、凭证、授权、版本和计费区间检查。它不会预留预算，也没有执行入口。</p>
            <button
              :disabled="providerBusy || !providerSetup.six_step_single_node_canary_preview_available"
              @click="prepareSingleNodeCanary"
            >
              生成单节点金丝雀预检（不联网）
            </button>

            <div v-if="providerSingleNodeCanaryPreview" class="eval-result pass">
              <strong>金丝雀只读预检通过：{{ providerSingleNodeCanaryPreview.passed_check_count }}/{{ providerSingleNodeCanaryPreview.check_count }}</strong>
              <span>调用范围：节点 {{ providerSingleNodeCanaryPreview.node_order }} · {{ providerSingleNodeCanaryPreview.node_key }} → 工具 {{ providerSingleNodeCanaryPreview.tool }}；仅使用合成案例 {{ providerSingleNodeCanaryPreview.synthetic_case_id }}。</span>
              <span>最小 Context：{{ providerSingleNodeCanaryPreview.field_names.join('、') }}；数据类别 {{ providerSingleNodeCanaryPreview.data_classes.join('、') }}；不含真实材料和锁定集。</span>
              <span>载荷：{{ providerSingleNodeCanaryPreview.payload_utf8_bytes }} UTF-8 bytes；估算输入 {{ providerSingleNodeCanaryPreview.estimated_input_tokens }} tokens；保守计费输入上限 {{ providerSingleNodeCanaryPreview.budgeted_input_tokens }} tokens；最大输出 {{ providerSingleNodeCanaryPreview.maximum_output_tokens }} tokens。</span>
              <span>费用边界：当前价格版本下最坏预留 ¥{{ providerSingleNodeCanaryPreview.worst_case_reservation_yuan.toFixed(6) }}；剩余 Eval 预算 ¥{{ providerSingleNodeCanaryPreview.eval_budget_remaining_yuan.toFixed(6) }}。实际费用必须等待 Provider usage，预检阶段未知。</span>
              <span>一次性确认计划：有效 {{ providerSingleNodeCanaryPreview.confirmation_token_ttl_seconds }} 秒，绑定载荷、Prompt、计划、组件、Provider、授权、模型、价格和费用上限；令牌原文不持久化。</span>
              <span>网络调用 0 · 模型调用 0 · 预算预留 0 · 请求审计写入 0 · 实际费用 ¥{{ providerSingleNodeCanaryPreview.actual_cost_yuan.toFixed(6) }}。</span>
              <span>载荷哈希：<code>{{ providerSingleNodeCanaryPreview.payload_sha256 }}</code></span>
              <span>确认计划哈希：<code>{{ providerSingleNodeCanaryPreview.confirmation_plan_sha256 }}</code></span>

              <details>
                <summary>查看 20 项只读预检检查</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="check in providerSingleNodeCanaryPreview.checks"
                    :key="check.check_id"
                  >
                    <strong>{{ check.check_id }}：通过</strong>
                  </li>
                </ul>
              </details>

              <details>
                <summary>查看将进入 Prompt 的合成 JD</summary>
                <pre class="canary-payload-preview">{{ providerSingleNodeCanaryPreview.materialized_job_description }}</pre>
              </details>

              <details>
                <summary>查看当前输出合同 / Prompt</summary>
                <pre class="canary-payload-preview">{{ providerSingleNodeCanaryPreview.materialized_output_contract }}</pre>
              </details>

              <details>
                <summary>查看精确序列化出站载荷</summary>
                <pre class="canary-payload-preview">{{ providerSingleNodeCanaryPreview.materialized_payload }}</pre>
              </details>

              <p><strong>安全边界：</strong>金丝雀只读确认计划不能被执行入口消费。生成预检不会连接百炼、不会写出站审计、不会预留预算，也不会把结果提交到 Agent 状态；后续执行阶段会重新生成一枚独立执行令牌并再次绑定全部条件。</p>
            </div>
          </div>

          <div class="provider-eval-box">
            <h3>一次性真实模型单节点金丝雀执行</h3>
            <p>这是本项目第一次允许真实业务节点调用模型。范围固定为 1 个合成 JD、节点 1、工具 <code>extract_job_requirements</code> 和最多 1 次计费调用；不含真实材料、锁定集，不自动重试，也不会推进 Agent 状态。</p>
            <button
              :disabled="providerBusy || !providerSetup.single_node_canary_execution_available"
              @click="prepareSingleNodeCanaryExecutionConfirmation"
            >
              生成一次性金丝雀执行确认（不联网）
            </button>

            <div v-if="providerSingleNodeCanaryExecutionPreview" class="eval-preview">
              <strong>最终执行确认尚未提交</strong>
              <span>固定范围：节点 {{ providerSingleNodeCanaryExecutionPreview.node_order }} · {{ providerSingleNodeCanaryExecutionPreview.node_key }} → {{ providerSingleNodeCanaryExecutionPreview.tool }}；合成案例 {{ providerSingleNodeCanaryExecutionPreview.synthetic_case_id }}。</span>
              <span>精确载荷哈希：<code>{{ providerSingleNodeCanaryExecutionPreview.payload_sha256 }}</code></span>
              <span>执行计划哈希：<code>{{ providerSingleNodeCanaryExecutionPreview.execution_plan_sha256 }}</code></span>
              <span>模型：{{ providerSingleNodeCanaryExecutionPreview.model_snapshot }}；最大输出 {{ providerSingleNodeCanaryExecutionPreview.maximum_output_tokens }} tokens。</span>
              <span>预算：已支出 ¥{{ providerSingleNodeCanaryExecutionPreview.eval_budget_spent_yuan.toFixed(6) }}；既有预留 ¥{{ providerSingleNodeCanaryExecutionPreview.eval_budget_preexisting_reserved_yuan.toFixed(6) }}；剩余 ¥{{ providerSingleNodeCanaryExecutionPreview.eval_budget_remaining_yuan.toFixed(6) }}。</span>
              <span><strong>本次最坏费用上限：¥{{ providerSingleNodeCanaryExecutionPreview.worst_case_reservation_yuan.toFixed(6) }}</strong>。实际费用由 Provider 返回的 token usage 结算。</span>
              <span>一次性令牌有效 {{ providerSingleNodeCanaryExecutionPreview.token_ttl_seconds }} 秒；出站前必须先持久化调用意图，返回后必须先写入 AES-GCM 加密制品。</span>
              <span>当前仍是预检：网络调用 0 · 模型调用 0 · 预算预留 0。</span>

              <label class="acknowledgement">
                <input
                  v-model="providerSingleNodeCanaryConfirmed"
                  type="checkbox"
                  :disabled="providerBusy"
                >
                我确认执行页面所示的固定合成载荷，最多产生 1 次计费模型调用，费用不超过 ¥{{ providerSingleNodeCanaryExecutionPreview.worst_case_reservation_yuan.toFixed(6) }}；不含真实材料或锁定集，失败或结果不确定时不自动重试。
              </label>

              <button
                class="danger-button"
                :disabled="providerBusy || !providerSingleNodeCanaryConfirmed"
                @click="executeSingleNodeCanary"
              >
                最终确认并执行 1 次真实模型调用（最高 ¥{{ providerSingleNodeCanaryExecutionPreview.worst_case_reservation_yuan.toFixed(6) }}）
              </button>
            </div>

            <div
              v-if="providerSetup.last_single_node_canary_result"
              :class="[
                'eval-result',
                providerSetup.last_single_node_canary_result.status === 'completed'
                  && providerSetup.last_single_node_canary_result.eval_gate === 'pass'
                  ? 'pass'
                  : 'fail',
              ]"
            >
              <strong v-if="providerSetup.last_single_node_canary_result.status === 'completed'">
                真实单节点金丝雀已完成：Eval {{ providerSetup.last_single_node_canary_result.eval_gate === 'pass' ? '通过' : '未通过' }}
              </strong>
              <strong v-else-if="providerSetup.last_single_node_canary_result.status === 'uncertain'">
                调用结果不确定：禁止自动或人工重复点击
              </strong>
              <strong v-else>Provider 出站前已关闭失败</strong>

              <span>Provider 出站：{{ providerSetup.last_single_node_canary_result.provider_dispatch_attempted ? '已尝试' : '未尝试' }}；加密暂存：{{ providerSetup.last_single_node_canary_result.provider_result_durably_staged ? '已完成' : '未完成' }}；预算状态：{{ providerSetup.last_single_node_canary_result.reservation_status }}。</span>
              <span v-if="providerSetup.last_single_node_canary_result.actual_cost_yuan !== null">Token：输入 {{ providerSetup.last_single_node_canary_result.input_tokens }} / 输出 {{ providerSetup.last_single_node_canary_result.output_tokens }}；实际费用 ¥{{ providerSetup.last_single_node_canary_result.actual_cost_yuan.toFixed(6) }}。</span>
              <span v-else>实际费用未知；最坏费用 ¥{{ providerSetup.last_single_node_canary_result.worst_case_reservation_yuan.toFixed(6) }} 保持占用，必须先人工核对 Provider 账单与审计记录。</span>
              <span v-if="providerSetup.last_single_node_canary_result.case_result">Gold：{{ providerSetup.last_single_node_canary_result.case_result.gold_skills.join('、') }}；模型：{{ providerSetup.last_single_node_canary_result.case_result.predicted_skills.join('、') }}。</span>
              <span v-if="providerSetup.last_single_node_canary_result.case_result">Precision {{ (providerSetup.last_single_node_canary_result.case_result.metrics.precision * 100).toFixed(1) }}% · Recall {{ (providerSetup.last_single_node_canary_result.case_result.metrics.recall * 100).toFixed(1) }}% · F1 {{ (providerSetup.last_single_node_canary_result.case_result.metrics.f1 * 100).toFixed(1) }}% · 来源准确率 {{ (providerSetup.last_single_node_canary_result.case_result.metrics.source_traceability_accuracy * 100).toFixed(1) }}%。</span>
              <span v-if="providerSetup.last_single_node_canary_result.failure_code">失败码：<code>{{ providerSetup.last_single_node_canary_result.failure_code }}</code></span>
              <span>事务：<code>{{ providerSetup.last_single_node_canary_result.transaction_id }}</code>；调用意图：<code>{{ providerSetup.last_single_node_canary_result.intent_id }}</code>。</span>
              <span>自动重试 {{ providerSetup.last_single_node_canary_result.automatic_retry_count }} · Agent 状态提交 0 · 下一图节点执行 0。</span>
            </div>

            <p><strong>安全边界：</strong>只有勾选确认并点击红色最终执行按钮才会联网。按钮提交后令牌立即失效；即使页面报错，也不能自行重试，必须先根据持久账本判断请求是否已经发出。</p>
            <p><strong>下一切片：</strong>先检查这一次真实调用的结果、费用和加密事务记录，再决定是否把真实模型开放到完整的合成六步 Eval；当前正式 Agent 仍是 No-Go。</p>
          </div>

          <div class="provider-eval-box">
            <h3>单个合成案例完整六步真实执行预检</h3>
            <p>这一步只把扩展范围从“1 个真实节点”收紧为“1 个固定校准案例的完整六步调用图”。它会展示 22 个节点、每个工具允许与禁止看到的 Context、条件分支、Token 上限、费用上限和用户停靠点；不会签发执行令牌，也没有运行按钮。</p>
            <button
              :disabled="providerBusy || !providerSetup.single_case_six_step_preflight_available"
              @click="prepareSingleCaseSixStepPreflight"
            >
              生成单案例六步真实执行预检（不联网）
            </button>

            <div v-if="providerSingleCaseSixStepPreflight" class="eval-result pass">
              <strong>单案例六步只读预检通过：{{ providerSingleCaseSixStepPreflight.passed_check_count }}/{{ providerSingleCaseSixStepPreflight.check_count }}</strong>
              <span>案例：{{ providerSingleCaseSixStepPreflight.fixture.case_id }} · {{ providerSingleCaseSixStepPreflight.fixture.role_label }} · {{ providerSingleCaseSixStepPreflight.fixture.evidence_shape }}。</span>
              <span><strong>数据集边界：</strong>这是 calibration 案例，Gold 状态仍为 Mentor 预标注、待人工确认；不是锁定集结果，不能用于发布宣称。</span>
              <span>调用图：共 {{ providerSingleCaseSixStepPreflight.node_count }} 个节点，其中模型 {{ providerSingleCaseSixStepPreflight.model_node_count }} 个、确定性代码 {{ providerSingleCaseSixStepPreflight.deterministic_node_count }} 个；实际条件路径预计 {{ providerSingleCaseSixStepPreflight.minimum_model_call_count }}–{{ providerSingleCaseSixStepPreflight.maximum_model_call_count }} 次模型调用。</span>
              <span>执行前已能精确物化 {{ providerSingleCaseSixStepPreflight.materialized_initial_node_count }} 个初始请求；其余 {{ providerSingleCaseSixStepPreflight.downstream_dynamic_model_node_count }} 个模型 Prompt 必须等待通过门禁的上游结果后逐节点即时物化。</span>
              <span>单案例硬上限：输入 {{ providerSingleCaseSixStepPreflight.maximum_budgeted_input_tokens }} tokens、输出 {{ providerSingleCaseSixStepPreflight.maximum_output_tokens }} tokens、费用 ¥{{ providerSingleCaseSixStepPreflight.case_worst_case_cost_yuan.toFixed(6) }}。</span>
              <span>当前两个已物化请求的合计费用上限：¥{{ providerSingleCaseSixStepPreflight.materialized_initial_cost_ceiling_yuan.toFixed(6) }}；Eval 已支出 ¥{{ providerSingleCaseSixStepPreflight.eval_budget_spent_yuan.toFixed(6) }}，已预留 ¥{{ providerSingleCaseSixStepPreflight.eval_budget_reserved_yuan.toFixed(6) }}，剩余 ¥{{ providerSingleCaseSixStepPreflight.eval_budget_remaining_yuan.toFixed(6) }}。</span>
              <span>预检哈希：<code>{{ providerSingleCaseSixStepPreflight.preview_sha256 }}</code></span>

              <details>
                <summary>查看固定合成 JD、简历与决策政策</summary>
                <p><strong>合成 JD</strong></p>
                <pre class="canary-payload-preview">{{ providerSingleCaseSixStepPreflight.fixture.job_description }}</pre>
                <p><strong>合成简历</strong></p>
                <pre class="canary-payload-preview">{{ providerSingleCaseSixStepPreflight.fixture.resume_text }}</pre>
                <ul class="eval-case-list">
                  <li>{{ providerSingleCaseSixStepPreflight.fixture.requirement_confirmation_policy }}</li>
                  <li>{{ providerSingleCaseSixStepPreflight.fixture.clarification_answer_policy }}</li>
                  <li>{{ providerSingleCaseSixStepPreflight.fixture.optimization_decision_policy }}</li>
                  <li>{{ providerSingleCaseSixStepPreflight.fixture.final_confirmation_policy }}</li>
                </ul>
              </details>

              <details>
                <summary>查看 {{ providerSingleCaseSixStepPreflight.user_checkpoint_boundaries.length }} 个人工停靠边界</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="boundary in providerSingleCaseSixStepPreflight.user_checkpoint_boundaries"
                    :key="boundary"
                  >
                    {{ boundary }}
                  </li>
                </ul>
              </details>

              <details>
                <summary>查看 22 个节点的 Context、依赖和费用上限</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="node in providerSingleCaseSixStepPreflight.node_preflights"
                    :key="node.node_key"
                  >
                    <strong>{{ node.order }}. {{ node.node_key }} → {{ node.tool }}</strong>
                    <span>用户步骤 {{ node.user_step }} · {{ node.business_stage }} · {{ node.owner }} · Context {{ node.context_resolution }}</span>
                    <span>依赖：{{ node.depends_on.length ? node.depends_on.join('、') : '无' }}；模式 {{ node.dependency_mode }}；条件：{{ node.condition }}</span>
                    <span>允许 Context：{{ node.allowed_context_fields.join('、') }}</span>
                    <span>禁止 Context：{{ node.forbidden_context_fields.join('、') }}</span>
                    <span>Token 上限：输入 {{ node.maximum_budgeted_input_tokens }} / 输出 {{ node.maximum_output_tokens }}；节点费用上限 ¥{{ node.node_worst_case_cost_yuan.toFixed(6) }}。</span>
                  </li>
                </ul>
              </details>

              <details>
                <summary>查看最初 2 个精确序列化请求</summary>
                <article
                  v-for="request in providerSingleCaseSixStepPreflight.materialized_initial_requests"
                  :key="request.node_key"
                >
                  <strong>{{ request.node_order }}. {{ request.node_key }} → {{ request.tool }}</strong>
                  <p>字段 {{ request.field_names.join('、') }} · {{ request.payload_utf8_bytes }} bytes · 估算/计费输入 {{ request.estimated_input_tokens }}/{{ request.budgeted_input_tokens }} · 最大输出 {{ request.maximum_output_tokens }} · 上限 ¥{{ request.materialized_worst_case_cost_yuan.toFixed(6) }}</p>
                  <p>载荷哈希：<code>{{ request.payload_sha256 }}</code></p>
                  <pre class="canary-payload-preview">{{ request.materialized_payload }}</pre>
                </article>
              </details>

              <details>
                <summary>查看 24 项预检检查</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="check in providerSingleCaseSixStepPreflight.checks"
                    :key="check.check_id"
                  >
                    <strong>{{ check.check_id }}：通过</strong>
                  </li>
                </ul>
              </details>

              <p><strong>安全边界：</strong>执行令牌 0 · 执行入口关闭 · 网络调用 0 · 模型调用 0 · 预算预留 0 · 请求审计写入 0 · 实际费用 ¥{{ providerSingleCaseSixStepPreflight.actual_cost_yuan.toFixed(6) }}。合成案例中的自动回答与方案决定只是 Eval 固定夹具，不等于替真实用户作出同意。</p>
              <p><strong>下一切片：</strong>在本预检人工通过后，才设计逐节点的一次性执行器；每条命令最多运行一个节点并写加密检查点，不会由一个按钮静默跑完 7–19 次调用。</p>
            </div>
          </div>

          <div class="provider-eval-box">
            <h3>单案例逐节点执行器检查点接力预检</h3>
            <p>这一步验证已完成的第 1 节点能否作为正式六步执行器的可信起点。它只读取并认证加密收据和状态哈希，不把模型原文返回页面，也不导入正式检查点、签发令牌或执行第 2 节点。</p>
            <button
              :disabled="providerBusy || !providerSetup.single_case_execution_bootstrap_preview_available"
              @click="prepareSingleCaseExecutionBootstrap"
            >
              生成检查点接力预检（不联网）
            </button>
            <div
              v-if="providerSingleCaseExecutionBootstrapError"
              class="provider-error"
              role="alert"
            >
              检查点接力预检未完成：{{ providerSingleCaseExecutionBootstrapError }}
            </div>

            <div v-if="providerSingleCaseExecutionBootstrap" class="eval-result pass">
              <strong>检查点接力只读预检通过：{{ providerSingleCaseExecutionBootstrap.passed_check_count }}/{{ providerSingleCaseExecutionBootstrap.check_count }}</strong>
              <span>运行：{{ providerSingleCaseExecutionBootstrap.run_id }}；来源工具案例：{{ providerSingleCaseExecutionBootstrap.source_tool_case_id }} → 六步场景：{{ providerSingleCaseExecutionBootstrap.case_id }}。</span>
              <span>已认证完成 {{ providerSingleCaseExecutionBootstrap.completed_node_count }} 个节点：{{ providerSingleCaseExecutionBootstrap.completed_node_keys.join('、') }}；唯一下一节点为 {{ providerSingleCaseExecutionBootstrap.next_node_order }}. {{ providerSingleCaseExecutionBootstrap.next_node_key }} → {{ providerSingleCaseExecutionBootstrap.next_tool }}。</span>
              <span>首节点累计 Token：输入 {{ providerSingleCaseExecutionBootstrap.cumulative_input_tokens }} / 输出 {{ providerSingleCaseExecutionBootstrap.cumulative_output_tokens }}；已结算 ¥{{ providerSingleCaseExecutionBootstrap.cumulative_actual_cost_yuan.toFixed(6) }}。</span>
              <span>下一节点最坏费用上限 ¥{{ providerSingleCaseExecutionBootstrap.next_node_worst_case_cost_yuan.toFixed(6) }}；当前 Eval 剩余 ¥{{ providerSingleCaseExecutionBootstrap.eval_budget_remaining_yuan.toFixed(6) }}。</span>
              <span>加密制品：<code>{{ providerSingleCaseExecutionBootstrap.source_artifact_id }}</code>；接力清单哈希：<code>{{ providerSingleCaseExecutionBootstrap.bootstrap_manifest_sha256 }}</code>。</span>

              <details>
                <summary>查看加密检查点收据哈希（不含模型原文）</summary>
                <ul class="eval-case-list">
                  <li>状态哈希：<code>{{ providerSingleCaseExecutionBootstrap.source_artifact_state_sha256 }}</code></li>
                  <li>密文信封哈希：<code>{{ providerSingleCaseExecutionBootstrap.source_artifact_envelope_sha256 }}</code></li>
                  <li>收据哈希：<code>{{ providerSingleCaseExecutionBootstrap.source_receipt_sha256 }}</code></li>
                  <li>加密状态内输出对象哈希：<code>{{ providerSingleCaseExecutionBootstrap.source_output_object_sha256 }}</code></li>
                </ul>
              </details>

              <details>
                <summary>查看唯一下一节点的精确出站载荷</summary>
                <p>字段 {{ providerSingleCaseExecutionBootstrap.next_request.field_names.join('、') }} · {{ providerSingleCaseExecutionBootstrap.next_request.payload_utf8_bytes }} bytes · 估算/计费输入 {{ providerSingleCaseExecutionBootstrap.next_request.estimated_input_tokens }}/{{ providerSingleCaseExecutionBootstrap.next_request.budgeted_input_tokens }} · 最大输出 {{ providerSingleCaseExecutionBootstrap.next_request.maximum_output_tokens }}。</p>
                <p>载荷哈希：<code>{{ providerSingleCaseExecutionBootstrap.next_request.payload_sha256 }}</code></p>
                <pre class="canary-payload-preview">{{ providerSingleCaseExecutionBootstrap.next_request.materialized_payload }}</pre>
              </details>

              <details>
                <summary>查看 {{ providerSingleCaseExecutionBootstrap.check_count }} 项接力检查</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="check in providerSingleCaseExecutionBootstrap.checks"
                    :key="check.check_id"
                  >
                    <strong>{{ check.check_id }}：通过</strong>
                  </li>
                </ul>
              </details>

              <p><strong>安全边界：</strong>工具案例不能直接冒充六步场景，后续必须重新绑定并加密生成新检查点。页面不包含首节点模型原文；正式检查点导入 0 · 执行令牌 0 · 执行入口关闭 · 网络调用 0 · 模型调用 0 · 预算预留 0 · 请求审计写入 0 · 新增费用 ¥{{ providerSingleCaseExecutionBootstrap.actual_cost_yuan.toFixed(6) }}。</p>
              <p><strong>下一切片：</strong>人工确认本接力预检后，再开放“导入检查点并生成第 2 节点一次性执行确认”；仍不会自动执行，更不会连续运行后续节点。</p>
            </div>
          </div>

          <div
            v-if="providerSingleCaseExecutionBootstrap"
            class="provider-eval-box"
          >
            <h3>受控重绑定、正式检查点导入与第 2 节点确认</h3>
            <p>这一步会保留金丝雀来源制品，把同一份已认证状态重新绑定到六步场景并加密为新的根检查点，再签发只绑定第 2 节点的 600 秒一次性令牌。它会写入本地加密制品和检查点账本，但不会连接 Provider、调用模型或预留费用。</p>
            <label class="acknowledgement eval-final-confirm">
              <input
                v-model="providerSingleCaseCheckpointHandoffConfirmed"
                type="checkbox"
                :disabled="providerBusy"
              >
              我确认执行受控跨案例重绑定：保留来源制品，生成并导入新的六步场景加密检查点，只签发第 2 节点一次性令牌，不执行节点、不联网且不产生费用。
            </label>
            <button
              :disabled="providerBusy || !providerSingleCaseCheckpointHandoffConfirmed"
              @click="commitSingleCaseCheckpointHandoffAction"
            >
              最终确认：导入检查点并签发第 2 节点令牌（不调用模型）
            </button>
            <div
              v-if="providerSingleCaseCheckpointHandoffError"
              class="provider-error"
              role="alert"
            >
              正式接力未完成：{{ providerSingleCaseCheckpointHandoffError }}
            </div>

            <div v-if="providerSingleCaseCheckpointHandoff" class="eval-result pass">
              <strong>受控接力通过：{{ providerSingleCaseCheckpointHandoff.passed_check_count }}/{{ providerSingleCaseCheckpointHandoff.check_count }}</strong>
              <span>来源：{{ providerSingleCaseCheckpointHandoff.source_tool_case_id }} / <code>{{ providerSingleCaseCheckpointHandoff.source_artifact_id }}</code></span>
              <span>目标：{{ providerSingleCaseCheckpointHandoff.target_case_id }} / 运行 {{ providerSingleCaseCheckpointHandoff.target_run_id }} / 新制品 <code>{{ providerSingleCaseCheckpointHandoff.target_artifact_id }}</code></span>
              <span>来源映射证明：<code>{{ providerSingleCaseCheckpointHandoff.mapping_proof_sha256 }}</code>；接力清单：<code>{{ providerSingleCaseCheckpointHandoff.handoff_manifest_sha256 }}</code>。</span>
              <span>正式检查点已停在唯一下一节点 {{ providerSingleCaseCheckpointHandoff.next_node_order }}. {{ providerSingleCaseCheckpointHandoff.next_node_key }} → {{ providerSingleCaseCheckpointHandoff.next_tool }}。</span>
              <span>一次性令牌有效 {{ providerSingleCaseCheckpointHandoff.execution_confirmation.token_ttl_seconds }} 秒，截止 {{ formatDateTime(providerSingleCaseCheckpointHandoff.execution_confirmation.expires_at) }}；令牌哈希 <code>{{ providerSingleCaseCheckpointHandoff.execution_confirmation.execution_token_sha256 }}</code>，原文不持久化也不显示。</span>
              <span>下一节点最坏费用上限 ¥{{ providerSingleCaseCheckpointHandoff.next_node_worst_case_cost_yuan.toFixed(6) }}；当前 Eval 剩余 ¥{{ providerSingleCaseCheckpointHandoff.eval_budget_remaining_yuan.toFixed(6) }}。</span>

              <details>
                <summary>查看第 2 节点精确载荷（仅合成简历）</summary>
                <p>字段 {{ providerSingleCaseCheckpointHandoff.next_request.field_names.join('、') }} · {{ providerSingleCaseCheckpointHandoff.next_request.payload_utf8_bytes }} bytes · 估算/计费输入 {{ providerSingleCaseCheckpointHandoff.next_request.estimated_input_tokens }}/{{ providerSingleCaseCheckpointHandoff.next_request.budgeted_input_tokens }} · 最大输出 {{ providerSingleCaseCheckpointHandoff.next_request.maximum_output_tokens }}。</p>
                <p>载荷哈希：<code>{{ providerSingleCaseCheckpointHandoff.next_request.payload_sha256 }}</code></p>
                <pre class="canary-payload-preview">{{ providerSingleCaseCheckpointHandoff.next_request.materialized_payload }}</pre>
              </details>

              <details>
                <summary>查看 {{ providerSingleCaseCheckpointHandoff.check_count }} 项正式接力检查</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="check in providerSingleCaseCheckpointHandoff.checks"
                    :key="check.check_id"
                  >
                    <strong>{{ check.check_id }}：通过</strong>
                  </li>
                </ul>
              </details>

              <p><strong>本地副作用：</strong>新增目标加密制品 1 · 正式检查点 1 · 来源制品保留 · 执行令牌 1（仅内存）。<strong>外部副作用：</strong>执行意图 0 · 第 2 节点执行 0 · 网络调用 0 · 模型调用 0 · 预算预留 0 · 请求审计写入 0 · 新增费用 ¥{{ providerSingleCaseCheckpointHandoff.actual_cost_yuan.toFixed(6) }}。</p>
              <p><strong>下一切片：</strong>令牌本身不是执行结果。后续还要在真正联网前重新核对令牌、检查点、精确 Prompt、隐私、授权与费用，然后提供独立的第 2 节点最终执行按钮。</p>
            </div>
          </div>

          <div
            v-if="providerSingleCaseCheckpointHandoff || providerSingleCaseNextNodeResult"
            class="provider-eval-box"
          >
            <h3>第 2 节点一次性真实执行 / Eval 门 / 检查点提交</h3>
            <p>这一切片只执行六步图中的第 2 节点 <code>extract_evidence → extract_resume_evidence</code>。先生成零联网预检，逐字展示将发送的合成简历、Prompt 合同、费用上限和检查点绑定；只有第二次最终确认才会发生最多 1 次真实模型调用。</p>
            <button
              :disabled="providerBusy || Boolean(providerSingleCaseNextNodeResult)"
              @click="prepareSingleCaseNextNodeExecutionAction"
            >
              第一步：生成第 2 节点真实执行预检（不联网）
            </button>

            <div
              v-if="providerSingleCaseNextNodeError"
              class="provider-error"
              role="alert"
            >
              第 2 节点执行未完成：{{ providerSingleCaseNextNodeError }}
            </div>

            <div v-if="providerSingleCaseNextNodePreview" class="eval-result pass">
              <strong>只读预检通过：{{ providerSingleCaseNextNodePreview.passed_check_count }}/{{ providerSingleCaseNextNodePreview.check_count }}</strong>
              <span>节点：{{ providerSingleCaseNextNodePreview.node_order }}. {{ providerSingleCaseNextNodePreview.node_key }} → {{ providerSingleCaseNextNodePreview.tool }}；校准案例 {{ providerSingleCaseNextNodePreview.calibration_case_id }}。</span>
              <span>正式根检查点：<code>{{ providerSingleCaseNextNodePreview.source_checkpoint_artifact_id }}</code>；状态哈希 <code>{{ providerSingleCaseNextNodePreview.source_checkpoint_state_sha256 }}</code>。</span>
              <span>Provider：{{ providerSingleCaseNextNodePreview.model_snapshot }}；Prompt {{ providerSingleCaseNextNodePreview.prompt_contract_version }}；Eval {{ providerSingleCaseNextNodePreview.eval_policy_version }}。</span>
              <span>输入估算/保守计费 {{ providerSingleCaseNextNodePreview.estimated_input_tokens }}/{{ providerSingleCaseNextNodePreview.budgeted_input_tokens }} tokens；最大输出 {{ providerSingleCaseNextNodePreview.maximum_output_tokens }} tokens。</span>
              <span>本次最坏费用上限 ¥{{ providerSingleCaseNextNodePreview.worst_case_reservation_yuan.toFixed(6) }}；当前 Eval 已用 ¥{{ providerSingleCaseNextNodePreview.eval_budget_spent_yuan.toFixed(6) }}，剩余 ¥{{ providerSingleCaseNextNodePreview.eval_budget_remaining_yuan.toFixed(6) }}。</span>
              <span>一次性令牌有效 {{ providerSingleCaseNextNodePreview.execution_confirmation.token_ttl_seconds }} 秒，截止 {{ formatDateTime(providerSingleCaseNextNodePreview.execution_confirmation.expires_at) }}；自动重试关闭，后续节点执行关闭。</span>

              <details open>
                <summary>查看将发送的完整合成简历</summary>
                <pre class="canary-payload-preview">{{ providerSingleCaseNextNodePreview.materialized_resume_text }}</pre>
              </details>

              <details>
                <summary>查看当前输出合同 / Prompt</summary>
                <pre class="canary-payload-preview">{{ providerSingleCaseNextNodePreview.materialized_output_contract }}</pre>
              </details>

              <details>
                <summary>查看最终序列化出站载荷</summary>
                <p>载荷 {{ providerSingleCaseNextNodePreview.payload_utf8_bytes }} UTF-8 bytes；载荷哈希 <code>{{ providerSingleCaseNextNodePreview.payload_sha256 }}</code>；输出合同哈希 <code>{{ providerSingleCaseNextNodePreview.output_contract_sha256 }}</code>。</p>
                <pre class="canary-payload-preview">{{ providerSingleCaseNextNodePreview.materialized_payload }}</pre>
              </details>

              <details>
                <summary>查看 {{ providerSingleCaseNextNodePreview.check_count }} 项执行前检查</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="check in providerSingleCaseNextNodePreview.checks"
                    :key="check.check_id"
                  >
                    <strong>{{ check.check_id }}：通过</strong>
                  </li>
                </ul>
              </details>

              <label class="acknowledgement eval-final-confirm">
                <input
                  v-model="providerSingleCaseNextNodeConfirmed"
                  type="checkbox"
                  :disabled="providerBusy || Boolean(providerSingleCaseNextNodeResult)"
                >
                我已核对上方完整合成简历、Prompt、模型、授权、检查点和费用上限；确认只调用第 2 节点一次。模型答案必须先通过既有 Eval 才能写入新检查点；失败不自动重试，也不执行第 3 节点。
              </label>
              <button
                :disabled="providerBusy || !providerSingleCaseNextNodeConfirmed || Boolean(providerSingleCaseNextNodeResult)"
                @click="runSingleCaseNextNodeAction"
              >
                最终确认：执行第 2 节点 1 次真实模型调用（最高 ¥{{ providerSingleCaseNextNodePreview.worst_case_reservation_yuan.toFixed(6) }}）
              </button>
            </div>

            <div
              v-if="providerSingleCaseNextNodeResult"
              class="eval-result"
              :class="providerSingleCaseNextNodeResult.eval_gate === 'pass' ? 'pass' : 'fail'"
            >
              <strong>第 2 节点结果：{{ providerSingleCaseNextNodeResult.status }} / Eval {{ providerSingleCaseNextNodeResult.eval_gate }}</strong>
              <span>Provider 发送 {{ providerSingleCaseNextNodeResult.provider_dispatch_attempted ? '已尝试' : '未发生' }}；预算 {{ providerSingleCaseNextNodeResult.reservation_status }}；自动重试 {{ providerSingleCaseNextNodeResult.automatic_retry_count }} 次。</span>
              <span v-if="providerSingleCaseNextNodeResult.actual_cost_yuan !== null">输入/输出 Token：{{ providerSingleCaseNextNodeResult.input_tokens }}/{{ providerSingleCaseNextNodeResult.output_tokens }}；实际费用 ¥{{ providerSingleCaseNextNodeResult.actual_cost_yuan.toFixed(6) }}。</span>
              <span v-if="providerSingleCaseNextNodeResult.case_result">证据 Precision {{ (providerSingleCaseNextNodeResult.case_result.metrics.precision * 100).toFixed(1) }}% · Recall {{ (providerSingleCaseNextNodeResult.case_result.metrics.recall * 100).toFixed(1) }}% · F1 {{ (providerSingleCaseNextNodeResult.case_result.metrics.f1 * 100).toFixed(1) }}% · 来源 {{ (providerSingleCaseNextNodeResult.case_result.metrics.source_traceability_accuracy * 100).toFixed(1) }}%。</span>
              <span>已完成节点：{{ providerSingleCaseNextNodeResult.completed_node_keys.join(' → ') }}；唯一下一节点：{{ providerSingleCaseNextNodeResult.next_node_keys.join('、') || '无' }}。</span>
              <span v-if="providerSingleCaseNextNodeResult.formal_eval_checkpoint_committed">模型结果已先加密暂存并通过 Eval，新的正式检查点为 <code>{{ providerSingleCaseNextNodeResult.checkpoint_after_artifact_id }}</code>。</span>
              <span v-else>模型结果没有进入新的正式检查点；失败码：{{ providerSingleCaseNextNodeResult.failure_code || '无' }}。</span>
              <p><strong>安全边界：</strong>本次没有真实材料、锁定集或业务 Agent 状态；第 3 节点没有执行。即使 Eval 通过，也必须在下一学习切片重新生成下一节点预检和一次性确认。</p>
            </div>
          </div>

          <div
            v-if="(providerSingleCaseNextNodeResult && providerSingleCaseNextNodeResult.eval_gate === 'pass') || providerSingleCaseMatchNodeResult"
            class="provider-eval-box"
          >
            <h3>第 3 节点受信任投影 / 一次性真实执行 / Eval 门</h3>
            <p>这一切片只执行 <code>match_initial → match_requirements_to_evidence</code>。后端先从第 2 节点加密检查点恢复并重新验证岗位要求与简历证据，再由确定性代码生成稳定 ID 和允许的派生元数据；模型只能判断关系，不能读取原始 JD/简历，也不能计算分数。</p>
            <button
              :disabled="providerBusy || Boolean(providerSingleCaseMatchNodeResult)"
              @click="prepareSingleCaseMatchNodeExecutionAction"
            >
              第一步：生成第 3 节点真实执行预检（不联网）
            </button>

            <div
              v-if="providerSingleCaseMatchNodeError"
              class="provider-error"
              role="alert"
            >
              第 3 节点执行未完成：{{ providerSingleCaseMatchNodeError }}
            </div>

            <div v-if="providerSingleCaseMatchNodePreview" class="eval-result pass">
              <strong>只读预检通过：{{ providerSingleCaseMatchNodePreview.passed_check_count }}/{{ providerSingleCaseMatchNodePreview.check_count }}</strong>
              <span>节点：{{ providerSingleCaseMatchNodePreview.node_order }}. {{ providerSingleCaseMatchNodePreview.node_key }} → {{ providerSingleCaseMatchNodePreview.tool }}；校准案例 {{ providerSingleCaseMatchNodePreview.calibration_case_id }}。</span>
              <span>来源检查点：<code>{{ providerSingleCaseMatchNodePreview.source_checkpoint_artifact_id }}</code>；受信任投影哈希 <code>{{ providerSingleCaseMatchNodePreview.trusted_projection_sha256 }}</code>。</span>
              <span>上游要求与证据均已按当前 Eval 重新验证；模型原文不出现在页面中，只展示最终结构化出站输入。</span>
              <span>Provider：{{ providerSingleCaseMatchNodePreview.model_snapshot }}；Prompt {{ providerSingleCaseMatchNodePreview.prompt_contract_version }}；Eval {{ providerSingleCaseMatchNodePreview.eval_policy_version }}。</span>
              <span>输入估算/保守计费 {{ providerSingleCaseMatchNodePreview.estimated_input_tokens }}/{{ providerSingleCaseMatchNodePreview.budgeted_input_tokens }} tokens；最大输出 {{ providerSingleCaseMatchNodePreview.maximum_output_tokens }} tokens。</span>
              <span>本次最坏费用上限 ¥{{ providerSingleCaseMatchNodePreview.worst_case_reservation_yuan.toFixed(6) }}；当前 Eval 已用 ¥{{ providerSingleCaseMatchNodePreview.eval_budget_spent_yuan.toFixed(6) }}，剩余 ¥{{ providerSingleCaseMatchNodePreview.eval_budget_remaining_yuan.toFixed(6) }}。</span>
              <span>一次性令牌有效 {{ providerSingleCaseMatchNodePreview.execution_confirmation.token_ttl_seconds }} 秒，截止 {{ formatDateTime(providerSingleCaseMatchNodePreview.execution_confirmation.expires_at) }}；自动重试关闭，第 4 节点执行关闭。</span>

              <details open>
                <summary>查看将发送的结构化岗位要求</summary>
                <pre class="canary-payload-preview">{{ providerSingleCaseMatchNodePreview.materialized_requirements }}</pre>
              </details>

              <details open>
                <summary>查看将发送的结构化简历证据</summary>
                <pre class="canary-payload-preview">{{ providerSingleCaseMatchNodePreview.materialized_evidence }}</pre>
              </details>

              <details>
                <summary>查看当前输出合同 / Prompt</summary>
                <pre class="canary-payload-preview">{{ providerSingleCaseMatchNodePreview.materialized_output_contract }}</pre>
              </details>

              <details>
                <summary>查看最终序列化出站载荷</summary>
                <p>载荷 {{ providerSingleCaseMatchNodePreview.payload_utf8_bytes }} UTF-8 bytes；载荷哈希 <code>{{ providerSingleCaseMatchNodePreview.payload_sha256 }}</code>；输出合同哈希 <code>{{ providerSingleCaseMatchNodePreview.output_contract_sha256 }}</code>。</p>
                <pre class="canary-payload-preview">{{ providerSingleCaseMatchNodePreview.materialized_payload }}</pre>
              </details>

              <details>
                <summary>查看 {{ providerSingleCaseMatchNodePreview.check_count }} 项执行前检查</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="check in providerSingleCaseMatchNodePreview.checks"
                    :key="check.check_id"
                  >
                    <strong>{{ check.check_id }}：通过</strong>
                  </li>
                </ul>
              </details>

              <label class="acknowledgement eval-final-confirm">
                <input
                  v-model="providerSingleCaseMatchNodeConfirmed"
                  type="checkbox"
                  :disabled="providerBusy || Boolean(providerSingleCaseMatchNodeResult)"
                >
                我已核对结构化 requirements、evidence、Prompt、模型、授权、检查点和费用上限；确认只调用第 3 节点一次。模型只能判断要求—证据关系，Eval 失败不提交检查点，不自动重试，也不执行确定性评分节点。
              </label>
              <button
                :disabled="providerBusy || !providerSingleCaseMatchNodeConfirmed || Boolean(providerSingleCaseMatchNodeResult)"
                @click="runSingleCaseMatchNodeAction"
              >
                最终确认：执行第 3 节点 1 次真实模型调用（最高 ¥{{ providerSingleCaseMatchNodePreview.worst_case_reservation_yuan.toFixed(6) }}）
              </button>
            </div>

            <div
              v-if="providerSingleCaseMatchNodeResult"
              class="eval-result"
              :class="providerSingleCaseMatchNodeResult.eval_gate === 'pass' ? 'pass' : 'fail'"
            >
              <strong>第 3 节点结果：{{ providerSingleCaseMatchNodeResult.status }} / Eval {{ providerSingleCaseMatchNodeResult.eval_gate }}</strong>
              <span>Provider 发送 {{ providerSingleCaseMatchNodeResult.provider_dispatch_attempted ? '已尝试' : '未发生' }}；预算 {{ providerSingleCaseMatchNodeResult.reservation_status }}；自动重试 {{ providerSingleCaseMatchNodeResult.automatic_retry_count }} 次。</span>
              <span v-if="providerSingleCaseMatchNodeResult.actual_cost_yuan !== null">输入/输出 Token：{{ providerSingleCaseMatchNodeResult.input_tokens }}/{{ providerSingleCaseMatchNodeResult.output_tokens }}；实际费用 ¥{{ providerSingleCaseMatchNodeResult.actual_cost_yuan.toFixed(6) }}。</span>
              <span v-if="providerSingleCaseMatchNodeResult.case_result">关系 Precision {{ (providerSingleCaseMatchNodeResult.case_result.metrics.relation_precision * 100).toFixed(1) }}% · Recall {{ (providerSingleCaseMatchNodeResult.case_result.metrics.relation_recall * 100).toFixed(1) }}% · F1 {{ (providerSingleCaseMatchNodeResult.case_result.metrics.relation_f1 * 100).toFixed(1) }}% · 主证据 {{ (providerSingleCaseMatchNodeResult.case_result.metrics.primary_selection_accuracy * 100).toFixed(1) }}% · 状态 {{ (providerSingleCaseMatchNodeResult.case_result.metrics.match_status_accuracy * 100).toFixed(1) }}%。</span>
              <span>已完成节点：{{ providerSingleCaseMatchNodeResult.completed_node_keys.join(' → ') }}；唯一下一节点：{{ providerSingleCaseMatchNodeResult.next_node_keys.join('、') || '无' }}。</span>
              <span v-if="providerSingleCaseMatchNodeResult.formal_eval_checkpoint_committed">匹配结果已先加密暂存并通过 Eval，新的正式检查点为 <code>{{ providerSingleCaseMatchNodeResult.checkpoint_after_artifact_id }}</code>。</span>
              <span v-else>匹配结果没有进入新的正式检查点；失败码：{{ providerSingleCaseMatchNodeResult.failure_code || '无' }}。</span>
              <p><strong>安全边界：</strong>本次没有原始 JD、原始简历、锁定集、评分上下文或业务 Agent 状态；第 4 节点 <code>score_initial</code> 没有执行。</p>
            </div>
          </div>

          <div
            v-if="(providerSingleCaseMatchNodeResult && providerSingleCaseMatchNodeResult.eval_gate === 'pass') || providerSingleCaseScoreNodeResult"
            class="provider-eval-box"
          >
            <h3>第 4 节点确定性评分 / 本地检查点提交</h3>
            <p>这一节点不调用模型。它从第 3 节点加密检查点恢复要求、证据和匹配关系，用版本化代码计算每项要求的评分贡献；确认后只提交第 4 节点，不执行第 5 节点。</p>
            <button
              class="secondary-button"
              :disabled="providerBusy || Boolean(providerSingleCaseScoreNodeResult)"
              @click="prepareSingleCaseScoreNodeExecutionAction"
            >
              第一步：生成第 4 节点本地评分预检（不联网、不计费）
            </button>

            <div
              v-if="providerSingleCaseScoreNodeError"
              class="eval-result fail"
            >
              第 4 节点未完成：{{ providerSingleCaseScoreNodeError }}
            </div>

            <div v-if="providerSingleCaseScoreNodePreview" class="eval-result pass">
              <strong>确定性预检通过：{{ providerSingleCaseScoreNodePreview.passed_check_count }}/{{ providerSingleCaseScoreNodePreview.check_count }}</strong>
              <span>节点：{{ providerSingleCaseScoreNodePreview.node_order }}. {{ providerSingleCaseScoreNodePreview.node_key }} → {{ providerSingleCaseScoreNodePreview.tool }}。</span>
              <span>评分策略：{{ providerSingleCaseScoreNodePreview.score_policy.version }}；校准状态 {{ providerSingleCaseScoreNodePreview.score_policy.calibration_status }}。</span>
              <span>当前匹配分：{{ providerSingleCaseScoreNodePreview.score.value ?? '区间分' }}；评估覆盖率 {{ (providerSingleCaseScoreNodePreview.score.evaluation_coverage * 100).toFixed(1) }}%；区间 {{ providerSingleCaseScoreNodePreview.score.uncertainty_lower }}–{{ providerSingleCaseScoreNodePreview.score.uncertainty_upper }}。</span>
              <span>已知/未知/总权重：{{ providerSingleCaseScoreNodePreview.score.known_weight }}/{{ providerSingleCaseScoreNodePreview.score.unknown_weight }}/{{ providerSingleCaseScoreNodePreview.score.total_weight }}；评分哈希 <code>{{ providerSingleCaseScoreNodePreview.score_sha256 }}</code>。</span>
              <span>网络 0、模型调用 0、Token 0、费用 ¥0；一次性令牌有效 {{ providerSingleCaseScoreNodePreview.execution_confirmation.token_ttl_seconds }} 秒，截止 {{ formatDateTime(providerSingleCaseScoreNodePreview.execution_confirmation.expires_at) }}。</span>

              <details open>
                <summary>查看 {{ providerSingleCaseScoreNodePreview.score.contributions.length }} 项可追溯评分贡献</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="item in providerSingleCaseScoreNodePreview.score.contributions"
                    :key="item.requirement_id"
                  >
                    <strong>{{ item.requirement_id }}：{{ item.status }}</strong>
                    <span>基础分 {{ item.base_score }} × 重要度 {{ item.importance }} × 证据系数 {{ item.evidence_coefficient }} × 重复折扣 {{ item.duplicate_discount }} = 加权点 {{ item.weighted_points }}</span>
                  </li>
                </ul>
              </details>

              <details>
                <summary>查看版本化评分参数</summary>
                <pre class="canary-payload-preview">{{ JSON.stringify(providerSingleCaseScoreNodePreview.score_policy, null, 2) }}</pre>
              </details>

              <details>
                <summary>查看 {{ providerSingleCaseScoreNodePreview.check_count }} 项本地检查</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="check in providerSingleCaseScoreNodePreview.checks"
                    :key="check.check_id"
                  >
                    <strong>{{ check.check_id }}：通过</strong>
                  </li>
                </ul>
              </details>

              <label class="acknowledgement eval-final-confirm">
                <input
                  v-model="providerSingleCaseScoreNodeConfirmed"
                  type="checkbox"
                  :disabled="providerBusy || Boolean(providerSingleCaseScoreNodeResult)"
                >
                我已核对评分策略、总分、区间和逐项贡献；确认只在本地提交第 4 节点检查点，不调用模型、不联网、不产生费用，也不执行第 5 节点。
              </label>
              <button
                :disabled="providerBusy || !providerSingleCaseScoreNodeConfirmed || Boolean(providerSingleCaseScoreNodeResult)"
                @click="runSingleCaseScoreNodeAction"
              >
                最终确认：提交第 4 节点确定性评分（¥0）
              </button>
            </div>

            <div
              v-if="providerSingleCaseScoreNodeResult"
              class="eval-result"
              :class="providerSingleCaseScoreNodeResult.deterministic_gate === 'pass' ? 'pass' : 'fail'"
            >
              <strong>第 4 节点结果：{{ providerSingleCaseScoreNodeResult.status }} / 本地门禁 {{ providerSingleCaseScoreNodeResult.deterministic_gate }}</strong>
              <span v-if="providerSingleCaseScoreNodeResult.score">匹配分 {{ providerSingleCaseScoreNodeResult.score.value ?? '区间分' }}；覆盖率 {{ (providerSingleCaseScoreNodeResult.score.evaluation_coverage * 100).toFixed(1) }}%；费用 ¥{{ providerSingleCaseScoreNodeResult.actual_cost_yuan.toFixed(6) }}。</span>
              <span>已完成节点：{{ providerSingleCaseScoreNodeResult.completed_node_keys.join(' → ') }}；唯一下一节点：{{ providerSingleCaseScoreNodeResult.next_node_keys.join('、') || '无' }}。</span>
              <span v-if="providerSingleCaseScoreNodeResult.formal_checkpoint_committed">确定性评分已加密暂存并提交，新正式检查点为 <code>{{ providerSingleCaseScoreNodeResult.checkpoint_after_artifact_id }}</code>。</span>
              <span v-else>评分没有进入新检查点；失败码：{{ providerSingleCaseScoreNodeResult.failure_code || '无' }}。</span>
              <p><strong>安全边界：</strong>Provider 未发送、网络未调用、预算未改变；第 5 节点 <code>questions_round_1</code> 没有执行。</p>
            </div>
          </div>

          <div
            v-if="providerSingleCaseScoreNodeResult && providerSingleCaseScoreNodeResult.deterministic_gate === 'pass'"
            class="eval-panel nested-eval-panel"
          >
            <h3>第 5 节点问题生成真实执行预检</h3>
            <p>
              本切片只从第 4 节点加密检查点恢复缺口，由本地策略决定选哪些问题；模型未来只负责问题措辞。
              生成预检不会联网、不会调用模型、不会预留预算，也不会执行第 5 节点。
            </p>
            <button
              :disabled="providerBusy"
              @click="prepareSingleCaseQuestionsNodePreflightAction"
            >
              生成第 5 节点真实执行预检（不联网）
            </button>

            <p
              v-if="providerSingleCaseQuestionsNodeError"
              class="eval-error"
            >
              第 5 节点预检未完成：{{ providerSingleCaseQuestionsNodeError }}
            </p>

            <div
              v-if="providerSingleCaseQuestionsNodePreflight"
              class="eval-result pass"
            >
              <strong>
                只读预检通过：{{ providerSingleCaseQuestionsNodePreflight.passed_check_count }}/{{ providerSingleCaseQuestionsNodePreflight.check_count }}
              </strong>
              <span>
                节点：{{ providerSingleCaseQuestionsNodePreflight.node_order }}. {{ providerSingleCaseQuestionsNodePreflight.node_key }} → {{ providerSingleCaseQuestionsNodePreflight.tool }}。
              </span>
              <span>
                候选缺口 {{ providerSingleCaseQuestionsNodePreflight.candidate_gap_count }} 个；本地策略选中 {{ providerSingleCaseQuestionsNodePreflight.selected_gap_count }} 个，延期 {{ providerSingleCaseQuestionsNodePreflight.deferred_gap_count }} 个，阈值以下 {{ providerSingleCaseQuestionsNodePreflight.below_threshold_gap_count }} 个。
              </span>
              <span>
                策略 {{ providerSingleCaseQuestionsNodePreflight.clarification_policy_version }}；Prompt {{ providerSingleCaseQuestionsNodePreflight.prompt_contract_version }}；Eval {{ providerSingleCaseQuestionsNodePreflight.eval_policy_version }}。
              </span>
              <span>
                输入估算/保守计费 {{ providerSingleCaseQuestionsNodePreflight.estimated_input_tokens }}/{{ providerSingleCaseQuestionsNodePreflight.budgeted_input_tokens }} tokens；最大输出 {{ providerSingleCaseQuestionsNodePreflight.maximum_output_tokens }} tokens。
              </span>
              <span>
                本次最坏费用上限 ¥{{ providerSingleCaseQuestionsNodePreflight.worst_case_reservation_yuan.toFixed(6) }}；当前 Eval 剩余 ¥{{ providerSingleCaseQuestionsNodePreflight.eval_budget_remaining_yuan.toFixed(6) }}。
              </span>

              <details open>
                <summary>查看本地策略选中的 {{ providerSingleCaseQuestionsNodePreflight.selected_gap_count }} 个缺口</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="gap in providerSingleCaseQuestionsNodePreflight.selected_gaps"
                    :key="gap.requirement_id"
                  >
                    <strong>#{{ gap.selection_rank }} {{ gap.normalized_skill }} · {{ gap.match_status }}</strong>
                    <span>要求 {{ gap.requirement_id }}；重要度 {{ gap.importance }}；信息增益 {{ gap.estimated_information_gain.toFixed(4) }}。</span>
                    <span>本地证据索引：{{ gap.related_evidence_ids.join('、') || '无' }}（不会发送给模型）。</span>
                  </li>
                </ul>
              </details>

              <p v-if="providerSingleCaseQuestionsNodePreflight.deferred_requirement_ids.length">
                <strong>本轮延期：</strong>{{ providerSingleCaseQuestionsNodePreflight.deferred_requirement_ids.join('、') }}；它没有被删除，只是受单轮 3 问预算约束。
              </p>

              <details>
                <summary>查看将发送的两个最小 Context 字段</summary>
                <p><strong>gaps</strong></p>
                <pre class="canary-payload-preview">{{ providerSingleCaseQuestionsNodePreflight.materialized_gaps }}</pre>
                <p><strong>question_history_index</strong></p>
                <pre class="canary-payload-preview">{{ providerSingleCaseQuestionsNodePreflight.materialized_question_history_index }}</pre>
              </details>

              <details>
                <summary>查看当前输出合同 / Prompt 边界</summary>
                <pre class="canary-payload-preview">{{ providerSingleCaseQuestionsNodePreflight.materialized_output_contract }}</pre>
              </details>

              <details>
                <summary>查看最终序列化出站载荷</summary>
                <pre class="canary-payload-preview">{{ providerSingleCaseQuestionsNodePreflight.materialized_payload }}</pre>
              </details>

              <details>
                <summary>查看 {{ providerSingleCaseQuestionsNodePreflight.check_count }} 项预检</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="check in providerSingleCaseQuestionsNodePreflight.checks"
                    :key="check.check_id"
                  >
                    <strong>{{ check.check_id }}：通过</strong>
                  </li>
                </ul>
              </details>

              <p>
                <strong>安全边界：</strong>证据片段、JD/简历原文、聊天历史、评分上下文、锁定集和真实材料均未进入载荷；网络 0、模型调用 0、预算预留 0、实际费用 ¥0。执行入口仍关闭。
              </p>
              <p>
                <strong>下一切片：</strong>只有重新生成并人工确认一份仍有效的预检后，才会开放独立的一次性第 5 节点执行入口；本按钮不能触发模型。
              </p>
            </div>
          </div>

          <div
            v-if="providerSingleCaseQuestionsNodePreflight && !providerSingleCaseQuestionsNodeResult"
            class="eval-panel nested-eval-panel"
          >
            <h3>第 5 节点一次性真实执行 / Eval / 检查点提交</h3>
            <p>
              这一步会重新验证第 4 节点检查点和刚才看到的两个 Context 字段。只有完成第二次预检并勾选最终确认后，才会最多调用模型一次；失败不自动重试，也不执行第 6 节点。
            </p>
            <button
              :disabled="providerBusy || Boolean(providerSingleCaseQuestionsNodeExecutionPreview)"
              @click="prepareSingleCaseQuestionsNodeExecutionAction"
            >
              第一步：生成第 5 节点一次性执行预检（不联网）
            </button>

            <p v-if="providerSingleCaseQuestionsNodeExecutionError" class="eval-error">
              第 5 节点执行未完成：{{ providerSingleCaseQuestionsNodeExecutionError }}
            </p>

            <div v-if="providerSingleCaseQuestionsNodeExecutionPreview" class="eval-result pass">
              <strong>执行预检通过：{{ providerSingleCaseQuestionsNodeExecutionPreview.passed_check_count }}/{{ providerSingleCaseQuestionsNodeExecutionPreview.check_count }}</strong>
              <span>一次性令牌有效 600 秒，截止 {{ formatDateTime(providerSingleCaseQuestionsNodeExecutionPreview.execution_confirmation.expires_at) }}；自动重试关闭。</span>
              <span>只发送 gaps 与 question_history_index；最大调用 1 次，最坏费用 ¥{{ providerSingleCaseQuestionsNodeExecutionPreview.worst_case_reservation_yuan.toFixed(6) }}。</span>
              <span>模型只写问题措辞；本地代码负责缺口选择、证据回忆提示、真实性提醒、稳定问题 ID 和最终检查点。</span>
              <details>
                <summary>查看最终发送载荷与 Prompt 合同</summary>
                <pre class="canary-payload-preview">{{ providerSingleCaseQuestionsNodeExecutionPreview.read_only_preflight.materialized_payload }}</pre>
              </details>
              <label class="acknowledgement eval-final-confirm">
                <input
                  v-model="providerSingleCaseQuestionsNodeConfirmed"
                  type="checkbox"
                  :disabled="providerBusy || Boolean(providerSingleCaseQuestionsNodeResult)"
                >
                我已核对两个出站字段、Prompt、模型、授权、检查点和费用上限；确认只调用第 5 节点一次。模型答案必须先通过当前 Eval 和本地确定性终结，失败不自动重试，也不执行第 6 节点。
              </label>
              <button
                :disabled="providerBusy || !providerSingleCaseQuestionsNodeConfirmed || Boolean(providerSingleCaseQuestionsNodeResult)"
                @click="runSingleCaseQuestionsNodeAction"
              >
                最终确认：执行第 5 节点 1 次真实模型调用（最高 ¥{{ providerSingleCaseQuestionsNodeExecutionPreview.worst_case_reservation_yuan.toFixed(6) }}）
              </button>
            </div>
          </div>

          <div
            v-if="providerSingleCaseQuestionsNodeResult"
            class="eval-panel nested-eval-panel"
          >
            <h3>第 5 节点一次性真实执行结果</h3>
            <div
              class="eval-result"
              :class="providerSingleCaseQuestionsNodeResult.eval_gate === 'pass' ? 'pass' : 'fail'"
            >
              <strong>第 5 节点结果：{{ providerSingleCaseQuestionsNodeResult.status }} / Eval {{ providerSingleCaseQuestionsNodeResult.eval_gate }}</strong>
              <span>Provider 发送 {{ providerSingleCaseQuestionsNodeResult.provider_dispatch_attempted ? '已尝试' : '未尝试' }}；预算 {{ providerSingleCaseQuestionsNodeResult.reservation_status }}；自动重试 {{ providerSingleCaseQuestionsNodeResult.automatic_retry_count }} 次。</span>
              <span v-if="providerSingleCaseQuestionsNodeResult.input_tokens !== null">输入/输出 Token：{{ providerSingleCaseQuestionsNodeResult.input_tokens }}/{{ providerSingleCaseQuestionsNodeResult.output_tokens }}；实际费用 ¥{{ (providerSingleCaseQuestionsNodeResult.actual_cost_yuan ?? 0).toFixed(6) }}。</span>
              <template v-if="providerSingleCaseQuestionsNodeResult.question_set">
                <strong>本地确定性终结的问题集</strong>
                <ul class="eval-case-list">
                  <li v-for="question in providerSingleCaseQuestionsNodeResult.question_set.questions" :key="question.question_id">
                    <strong>#{{ question.selection_rank }} {{ question.prompt }}</strong>
                    <span>为什么问：{{ question.why_asked }}</span>
                    <span>真实性提醒：{{ question.truthfulness_reminder }}</span>
                  </li>
                </ul>
              </template>
              <span>已完成节点：{{ providerSingleCaseQuestionsNodeResult.completed_node_keys.join(' → ') }}；唯一下一节点：{{ providerSingleCaseQuestionsNodeResult.next_node_keys.join('、') || '无' }}。</span>
              <span v-if="providerSingleCaseQuestionsNodeResult.formal_eval_checkpoint_committed">问题集已加密暂存并提交，新正式检查点为 <code>{{ providerSingleCaseQuestionsNodeResult.checkpoint_after_artifact_id }}</code>。</span>
              <span v-else>没有推进检查点；失败码：{{ providerSingleCaseQuestionsNodeResult.failure_code || '无' }}。</span>
              <p><strong>安全边界：</strong>第 6 节点没有执行；真实业务 Agent 状态没有写入；问题正文只在加密检查点保存，不进入普通 Eval 账本。</p>
            </div>
          </div>

          <div
            v-if="providerSingleCaseQuestionsNodeResult?.eval_gate === 'pass'"
            class="eval-panel nested-eval-panel"
          >
            <h3>第一个回答停靠点 / 第 6 节点只读预检</h3>
            <p>
              这一步从第 5 节点加密检查点恢复排序第 1 的问题，并绑定一份固定合成回答。它只展示“用户准备提交什么”和第 6 节点未来最小可见 Context；不提交回答、不签发节点执行令牌、不联网。
            </p>
            <button
              :disabled="providerBusy || Boolean(providerSingleCaseFirstAnswerPreflight)"
              @click="prepareSingleCaseFirstAnswerPreflightAction"
            >
              生成第 1 个合成回答停靠点预检（不联网）
            </button>

            <p v-if="providerSingleCaseFirstAnswerError" class="eval-error">
              回答停靠点预检未完成：{{ providerSingleCaseFirstAnswerError }}
            </p>

            <div v-if="providerSingleCaseFirstAnswerPreflight" class="eval-result pass">
              <strong>
                回答停靠点只读预检通过：{{ providerSingleCaseFirstAnswerPreflight.passed_check_count }}/{{ providerSingleCaseFirstAnswerPreflight.check_count }}
              </strong>
              <span>
                节点：{{ providerSingleCaseFirstAnswerPreflight.node_order }}.
                {{ providerSingleCaseFirstAnswerPreflight.node_key }} → {{ providerSingleCaseFirstAnswerPreflight.tool }}。
              </span>
              <span>
                来源检查点：<code>{{ providerSingleCaseFirstAnswerPreflight.source_checkpoint_artifact_id }}</code>；
                问题集与排序第 1 的问题均已重新认证。
              </span>

              <article class="eval-case-item">
                <strong>#1 {{ providerSingleCaseFirstAnswerPreflight.first_question_skill }} 问题</strong>
                <span>{{ providerSingleCaseFirstAnswerPreflight.first_question_prompt }}</span>
                <span>真实性提醒：{{ providerSingleCaseFirstAnswerPreflight.first_question_truthfulness_reminder }}</span>
              </article>

              <article class="eval-case-item">
                <strong>固定合成回答（不代表你的真实经历）</strong>
                <span>{{ providerSingleCaseFirstAnswerPreflight.synthetic_answer_text }}</span>
                <span>
                  经历选项：did；回答事件：
                  <code>{{ providerSingleCaseFirstAnswerPreflight.answer_event_id }}</code>
                </span>
              </article>

              <details>
                <summary>查看 2 条原子陈述与精确来源位置</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="statement in providerSingleCaseFirstAnswerPreflight.answer_statements"
                    :key="statement.statement_id"
                  >
                    <strong>{{ statement.statement_id }}</strong>
                    <span>{{ statement.text }}</span>
                    <span>字符位置 {{ statement.start }}–{{ statement.end }}；原文校验通过。</span>
                  </li>
                </ul>
              </details>

              <span>
                输入估算/保守计费
                {{ providerSingleCaseFirstAnswerPreflight.estimated_input_tokens }}/{{ providerSingleCaseFirstAnswerPreflight.budgeted_input_tokens }}
                tokens；最大输出 {{ providerSingleCaseFirstAnswerPreflight.maximum_output_tokens }} tokens。
              </span>
              <span>
                未来单次最坏费用上限 ¥{{ providerSingleCaseFirstAnswerPreflight.worst_case_reservation_yuan.toFixed(6) }}；
                当前 Eval 剩余 ¥{{ providerSingleCaseFirstAnswerPreflight.eval_budget_remaining_yuan.toFixed(6) }}。
              </span>

              <details>
                <summary>查看未来只允许发送的 5 个最小 Context 字段</summary>
                <strong>question</strong>
                <pre class="canary-payload-preview">{{ providerSingleCaseFirstAnswerPreflight.materialized_question }}</pre>
                <strong>answer</strong>
                <pre class="canary-payload-preview">{{ providerSingleCaseFirstAnswerPreflight.materialized_answer }}</pre>
                <strong>requirements</strong>
                <pre class="canary-payload-preview">{{ providerSingleCaseFirstAnswerPreflight.materialized_requirements }}</pre>
                <strong>evidence</strong>
                <pre class="canary-payload-preview">{{ providerSingleCaseFirstAnswerPreflight.materialized_evidence }}</pre>
                <strong>conflicts</strong>
                <pre class="canary-payload-preview">{{ providerSingleCaseFirstAnswerPreflight.materialized_conflicts }}</pre>
              </details>

              <details>
                <summary>查看最终序列化载荷与输出合同</summary>
                <pre class="canary-payload-preview">{{ providerSingleCaseFirstAnswerPreflight.materialized_payload }}</pre>
                <pre class="canary-payload-preview">{{ providerSingleCaseFirstAnswerPreflight.materialized_output_contract }}</pre>
              </details>

              <details>
                <summary>查看 {{ providerSingleCaseFirstAnswerPreflight.check_count }} 项停靠点检查</summary>
                <ul class="eval-case-list">
                  <li
                    v-for="check in providerSingleCaseFirstAnswerPreflight.checks"
                    :key="check.check_id"
                  >
                    <strong>{{ check.check_id }}：通过</strong>
                  </li>
                </ul>
              </details>

              <p>
                <strong>安全边界：</strong>当前回答未持久化；其余两道问题、JD/简历原文、聊天、评分上下文、锁定集和真实材料均未进入载荷。网络 0、模型调用 0、预算预留 0、实际费用 ¥0，第 6 节点执行入口仍关闭。
              </p>
              <p>
                <strong>下一切片：</strong>把这份合成回答作为独立用户事件加密提交，并签发只绑定第 6 节点的一次性执行确认；本按钮不能提交回答或调用模型。
              </p>
            </div>
          </div>

          <div class="button-row provider-delete-row">
            <button class="danger-button" :disabled="providerBusy" @click="removeProviderConfiguration">删除本地 Provider 配置</button>
          </div>
        </div>
      </template>
    </section>

    <section v-if="session" class="persistence-panel">
      <div class="persistence-heading">
        <div>
          <span class="eyebrow">本地隐私 · 加密保存</span>
          <h2>默认仍是临时会话</h2>
          <p>只有主动点击保存才会写入本机 SQLite；敏感状态在写入前使用每项目密钥认证加密。</p>
        </div>
        <span v-if="currentSavedProject" class="version-tag">保存版本 v{{ currentSavedProject.save_version }}</span>
      </div>
      <label class="acknowledgement persistence-ack">
        <input v-model="recoveryLimitAcknowledged" type="checkbox" :disabled="busy">
        我知道：Windows 凭据丢失、系统重装或只复制数据库时，项目可能无法恢复；本功能不提供找回口令或跨电脑迁移。
      </label>
      <div class="button-row">
        <button class="secondary-button" :disabled="!canSaveProject" @click="persistCurrentProject">
          {{ currentSavedProject ? '保存当前变更' : '将当前会话加密保存到本机' }}
        </button>
        <span v-if="currentSavedProject && currentSavedProject.state_version === session.state_version" class="saved-state">当前状态已保存</span>
      </div>
      <div v-if="savedProjects.length" class="saved-project-list">
        <article v-for="project in savedProjects" :key="project.project_id">
          <div>
            <strong>本地项目 {{ project.project_id.slice(0, 8) }}</strong>
            <p>保存 v{{ project.save_version }} · 状态 v{{ project.state_version }} · {{ formatDateTime(project.updated_at) }}</p>
            <small :class="{ 'missing-key': project.key_status === 'missing' }">{{ project.key_status === 'available' ? '项目密钥可用' : '项目密钥缺失，只能清理记录' }}</small>
          </div>
          <div class="button-row">
            <button class="secondary-button" :disabled="busy || project.key_status !== 'available' || session.session_id === project.source_session_id" @click="restoreSavedProject(project)">
              {{ session.session_id === project.source_session_id ? '当前已打开' : '打开' }}
            </button>
            <button class="danger-button" :disabled="busy" @click="removeSavedProject(project)">删除</button>
          </div>
        </article>
      </div>
    </section>

    <nav class="steps" aria-label="Agent 进度">
      <div v-for="(label, index) in stepLabels" :key="label" :class="['step', { active: activeStep >= index + 1 }]">
        <span>{{ index + 1 }}</span>
        <p>{{ label }}</p>
      </div>
    </nav>

    <div v-if="errorMessage" class="error-card" role="alert">
      <strong>本步骤未完成，后端状态没有被跳过</strong>
      <p>{{ errorMessage }}</p>
    </div>

    <section class="panel">
      <div class="panel-heading">
        <div><span class="step-label">步骤 1</span><h2>提交合成材料</h2></div>
        <span v-if="session?.materials" class="version-tag">材料 v{{ session.materials.version }}</span>
      </div>
      <p v-if="session?.requirements" class="invalidation-tip">
        再次提交会使当前要求、证据、方案、草稿、评审和最终输出全部失效，并从新材料重新计算。
      </p>
      <div class="material-grid">
        <div class="material-field">
          <label><span>合成岗位描述</span><textarea v-model="jobDescription" rows="6" :disabled="busy" /></label>
          <label class="file-picker">
            <span>或导入 TXT / MD / 文字层 PDF / DOCX</span>
            <input type="file" accept=".txt,.md,.pdf,.docx" :disabled="busy || !syntheticAcknowledged" @change="parseMaterialFile($event, 'job')">
          </label>
          <article v-if="jobFilePreview" class="file-preview-card">
            <div class="file-preview-meta">
              <strong>{{ jobFilePreview.original_file_name }}</strong>
              <span>{{ jobFilePreview.document_format.toUpperCase() }} · {{ jobFilePreview.character_count }} 字符<span v-if="jobFilePreview.page_count"> · {{ jobFilePreview.page_count }} 页</span></span>
            </div>
            <pre>{{ jobFilePreview.full_text }}</pre>
            <p v-for="warning in jobFilePreview.warnings" :key="warning" class="file-warning">{{ warning }}</p>
            <button v-if="!jobFilePreview.confirmed" class="secondary-button" :disabled="busy" @click="confirmParsedFile('job')">确认解析内容并填入岗位描述</button>
            <div v-else class="confirmed-banner">该解析版本已确认；修改上方文本会使此确认失效。</div>
          </article>
        </div>
        <div class="material-field">
          <label><span>合成简历文本</span><textarea v-model="resumeText" rows="6" :disabled="busy" /></label>
          <label class="file-picker">
            <span>或导入 TXT / MD / 文字层 PDF / DOCX</span>
            <input type="file" accept=".txt,.md,.pdf,.docx" :disabled="busy || !syntheticAcknowledged" @change="parseMaterialFile($event, 'resume')">
          </label>
          <article v-if="resumeFilePreview" class="file-preview-card">
            <div class="file-preview-meta">
              <strong>{{ resumeFilePreview.original_file_name }}</strong>
              <span>{{ resumeFilePreview.document_format.toUpperCase() }} · {{ resumeFilePreview.character_count }} 字符<span v-if="resumeFilePreview.page_count"> · {{ resumeFilePreview.page_count }} 页</span></span>
            </div>
            <pre>{{ resumeFilePreview.full_text }}</pre>
            <p v-for="warning in resumeFilePreview.warnings" :key="warning" class="file-warning">{{ warning }}</p>
            <button v-if="!resumeFilePreview.confirmed" class="secondary-button" :disabled="busy" @click="confirmParsedFile('resume')">确认解析内容并填入简历文本</button>
            <div v-else class="confirmed-banner">该解析版本已确认；修改上方文本会使此确认失效。</div>
          </article>
        </div>
      </div>
      <label class="acknowledgement">
        <input v-model="syntheticAcknowledged" type="checkbox" :disabled="busy">
        我确认以上内容以及准备导入的文件完全是虚构的学习材料，不包含真实个人信息。
      </label>
      <p class="upload-boundary">选择文件前必须先勾选确认；解析只生成预览，不会自动覆盖文本或进入材料账本。</p>
      <button class="primary-button" :disabled="!canSubmitMaterials" @click="submitMaterials">
        {{ busy ? '处理中…' : session?.materials ? '提交新版本并重新分析' : '提交并提取岗位要求' }}
      </button>
    </section>

    <section v-if="session?.requirements" class="panel">
      <div class="panel-heading">
        <div><span class="step-label">步骤 2</span><h2>确认岗位要求</h2></div>
        <span class="version-tag">要求 v{{ session.requirements.version }}</span>
      </div>
      <p class="section-description">每项要求都必须能回到 JD 原文；确认集合后，后端才允许继续匹配。</p>
      <div class="requirement-list">
        <article v-for="requirement in session.requirements.requirements" :key="requirement.requirement_id" class="requirement-card">
          <div class="requirement-title">
            <strong>{{ requirement.normalized_skill }}</strong>
            <span>{{ requirement.requirement_type === 'core' ? '核心' : '加分' }}</span>
            <span>重要度 {{ requirement.importance }}/5</span>
          </div>
          <p>{{ requirement.reason }}</p>
          <div v-for="source in requirement.source_refs" :key="`${source.start}-${source.end}`">
            <blockquote>{{ source.text }}</blockquote><small>{{ source.locator }}</small>
          </div>
        </article>
      </div>
      <button v-if="!session.requirements.confirmed" class="primary-button" :disabled="busy" @click="confirmRequirements">
        {{ busy ? '计算中…' : '确认当前要求并计算初始匹配' }}
      </button>
      <div v-else class="confirmed-banner">该要求版本已由用户确认。</div>
    </section>

    <section v-if="session?.initial_score && session.requirements" class="panel">
      <div class="panel-heading">
        <div><span class="step-label">步骤 3</span><h2>查看初始匹配</h2></div>
        <span class="version-tag">策略 {{ session.initial_score.policy_version }}</span>
      </div>
      <div class="score-grid">
        <div class="score-card primary-score"><span>已判断部分得分</span><strong>{{ session.initial_score.value ?? '—' }}</strong></div>
        <div class="score-card"><span>评估覆盖率</span><strong>{{ percent(session.initial_score.evaluation_coverage) }}</strong></div>
        <div class="score-card"><span>不确定区间</span><strong>{{ session.initial_score.uncertainty_lower }}–{{ session.initial_score.uncertainty_upper }}</strong></div>
      </div>
      <ul v-if="session.initial_score.warnings.length" class="warning-list"><li v-for="warning in session.initial_score.warnings" :key="warning">{{ warning }}</li></ul>
      <p class="score-explanation">{{ session.initial_score.explanation }}</p>
      <div class="match-list">
        <article v-for="row in matchRows" :key="row.requirement.requirement_id" class="match-row">
          <div class="match-detail">
            <strong>{{ row.requirement.normalized_skill }}</strong>
            <p>{{ row.match?.reason ?? '尚未生成匹配结果。' }}</p>
            <div v-if="row.evidence" class="evidence-source">
              <span>简历原文证据</span><blockquote>{{ row.evidence.claim }}</blockquote><small>{{ row.evidence.source_ref.locator }}</small>
            </div>
            <div v-else-if="row.match?.missing_evidence.length" class="missing-evidence">缺少：{{ row.match.missing_evidence.join('；') }}</div>
            <small v-if="row.contribution" class="score-contribution">
              评分贡献：基础分 {{ row.contribution.base_score }} × 重要度 {{ row.contribution.importance }} × 重复折扣 {{ row.contribution.duplicate_discount }} = {{ row.contribution.weighted_points }}
            </small>
          </div>
          <span :class="['match-status', row.match?.status]">{{ matchStatusLabel(row.match?.status) }}</span>
        </article>
      </div>
      <button v-if="session.stage === 'initial_match' && !session.clarification" class="primary-button" :disabled="busy" @click="beginClarification">
        开始有界补证据
      </button>
    </section>

    <section v-if="session?.clarification" class="panel">
      <div class="panel-heading">
        <div><span class="step-label">步骤 4</span><h2>交互式补证据</h2></div>
        <span class="version-tag">澄清账本 v{{ session.clarification.version }} · 策略 {{ session.clarification_policy_version }}</span>
      </div>
      <p class="section-description">每轮整组提交，最多 3 个问题、最多两轮。例子只是回忆提示，不会自动成为你的证据。</p>

      <div v-if="activeQuestionSet" class="question-list">
        <div class="metric-grid">
          <div><span>本轮问题预算</span><strong>{{ activeQuestionSet.question_budget }}</strong></div>
          <div><span>候选高价值缺口</span><strong>{{ activeQuestionSet.candidate_gap_count }}</strong></div>
          <div><span>最低信息增益</span><strong>{{ percent(activeQuestionSet.minimum_information_gain) }}</strong></div>
        </div>
        <article v-for="question in activeQuestionSet.questions" :key="question.question_id" class="question-card">
          <div class="card-meta"><span>第 {{ question.round_number }} 轮</span><span>优先级 #{{ question.selection_rank }}</span><span>预计信息增益 {{ percent(question.estimated_information_gain) }}</span><span>要求 {{ question.requirement_id }}</span></div>
          <h3>{{ question.prompt }}</h3>
          <p><strong>为什么问：</strong>{{ question.why_asked }}</p>
          <p><strong>大白话：</strong>{{ question.plain_language_explanation }}</p>
          <details v-if="question.dynamic_memory_prompts.length || question.generic_examples.length">
            <summary>展开回忆提示与非证据示例</summary>
            <ul><li v-for="item in question.dynamic_memory_prompts" :key="item">{{ item }}</li></ul>
            <ul><li v-for="item in question.generic_examples" :key="item">示例：{{ item }}</li></ul>
          </details>
          <label class="full-field">
            <input v-model="skippedQuestionDrafts[question.question_id]" type="checkbox" :disabled="busy">
            暂时跳过这个可选问题（不代表不会、没有经历或不满足要求）
          </label>
          <div class="answer-grid">
            <label class="full-field"><span>经历程度 *</span>
              <select v-model="answerDrafts[question.question_id].experienceLevel" :disabled="busy || skippedQuestionDrafts[question.question_id]">
                <option value="" disabled>请选择</option>
                <option v-for="option in experienceOptions" :key="option.value" :value="option.value">{{ option.label }}</option>
              </select>
            </label>
            <label class="full-field"><span>先用自己的话回答 *</span><textarea v-model="answerDrafts[question.question_id].rawText" rows="3" :disabled="busy || skippedQuestionDrafts[question.question_id]" /></label>
            <label><span>当时的任务</span><input v-model="answerDrafts[question.question_id].task" :disabled="busy || skippedQuestionDrafts[question.question_id]"></label>
            <label><span>自己的动作</span><input v-model="answerDrafts[question.question_id].actions" :disabled="busy || skippedQuestionDrafts[question.question_id]"></label>
            <label><span>工具或方法</span><input v-model="answerDrafts[question.question_id].toolsOrMethods" :disabled="busy || skippedQuestionDrafts[question.question_id]"></label>
            <label><span>遇到的困难</span><input v-model="answerDrafts[question.question_id].challenge" :disabled="busy || skippedQuestionDrafts[question.question_id]"></label>
            <label><span>真实结果</span><input v-model="answerDrafts[question.question_id].result" :disabled="busy || skippedQuestionDrafts[question.question_id]"></label>
            <label><span>自己做的决策</span><input v-model="answerDrafts[question.question_id].decisions" :disabled="busy || skippedQuestionDrafts[question.question_id]"></label>
            <label class="full-field"><span>协作边界</span><input v-model="answerDrafts[question.question_id].collaborationBoundaries" :disabled="busy || skippedQuestionDrafts[question.question_id]"></label>
          </div>
          <p class="truth-reminder">{{ question.truthfulness_reminder }}</p>
        </article>
        <p class="score-explanation">{{ activeQuestionSet.stopping_suggestion }}</p>
        <button class="primary-button" :disabled="!canSubmitClarification" @click="submitCurrentClarificationRound">整轮提交并验证来源</button>
      </div>

      <div v-else-if="reopenedQuestion" class="question-list">
        <div class="confirmed-banner">你重新打开了此前暂时跳过的问题。原跳过记录仍会保留，只有本次补答通过验证后才会参与重新匹配。</div>
        <article class="question-card">
          <div class="card-meta"><span>重新打开</span><span>要求 {{ reopenedQuestion.requirement_id }}</span></div>
          <h3>{{ reopenedQuestion.prompt }}</h3>
          <p><strong>为什么问：</strong>{{ reopenedQuestion.why_asked }}</p>
          <div class="answer-grid">
            <label class="full-field"><span>经历程度 *</span>
              <select v-model="answerDrafts[reopenedQuestion.question_id].experienceLevel" :disabled="busy">
                <option value="" disabled>请选择</option>
                <option v-for="option in experienceOptions" :key="option.value" :value="option.value">{{ option.label }}</option>
              </select>
            </label>
            <label class="full-field"><span>先用自己的话回答 *</span><textarea v-model="answerDrafts[reopenedQuestion.question_id].rawText" rows="3" :disabled="busy" /></label>
            <label><span>当时的任务</span><input v-model="answerDrafts[reopenedQuestion.question_id].task" :disabled="busy"></label>
            <label><span>自己的动作</span><input v-model="answerDrafts[reopenedQuestion.question_id].actions" :disabled="busy"></label>
            <label><span>工具或方法</span><input v-model="answerDrafts[reopenedQuestion.question_id].toolsOrMethods" :disabled="busy"></label>
            <label><span>遇到的困难</span><input v-model="answerDrafts[reopenedQuestion.question_id].challenge" :disabled="busy"></label>
            <label><span>真实结果</span><input v-model="answerDrafts[reopenedQuestion.question_id].result" :disabled="busy"></label>
            <label><span>自己做的决策</span><input v-model="answerDrafts[reopenedQuestion.question_id].decisions" :disabled="busy"></label>
            <label class="full-field"><span>协作边界</span><input v-model="answerDrafts[reopenedQuestion.question_id].collaborationBoundaries" :disabled="busy"></label>
          </div>
          <p class="truth-reminder">{{ reopenedQuestion.truthfulness_reminder }}</p>
        </article>
        <button class="primary-button" :disabled="!canSubmitReopenedClarification" @click="submitReopenedAnswer">提交补答并重新验证</button>
      </div>

      <div v-else-if="session.clarification.completed" class="completion-block">
        <div class="confirmed-banner">澄清已停止：{{ session.clarification.stop_reason }}</div>
        <div v-if="reopenableSkippedQuestions.length" class="question-list">
          <p class="section-description">以下问题只是暂时跳过，没有被系统解释成“不会”或“没有经历”。你可以在进入优化计划前一次重新打开一个问题。</p>
          <article v-for="question in reopenableSkippedQuestions" :key="question.question_id" class="question-card">
            <h3>{{ question.prompt }}</h3>
            <button class="secondary-button" :disabled="busy" @click="reopenSkippedQuestion(question.question_id)">重新打开并补答</button>
          </article>
        </div>
        <div v-if="session.clarified_score" class="score-grid compact-scores">
          <div class="score-card primary-score"><span>补证据后已判断部分</span><strong>{{ session.clarified_score.value ?? '—' }}</strong></div>
          <div class="score-card"><span>评估覆盖率</span><strong>{{ percent(session.clarified_score.evaluation_coverage) }}</strong></div>
          <div class="score-card"><span>不确定区间</span><strong>{{ session.clarified_score.uncertainty_lower }}–{{ session.clarified_score.uncertainty_upper }}</strong></div>
        </div>
        <ul v-if="session.clarified_score?.warnings.length" class="warning-list"><li v-for="warning in session.clarified_score.warnings" :key="warning">{{ warning }}</li></ul>
        <button v-if="!session.optimization_plan" class="primary-button" :disabled="busy" @click="createOptimizationPlan">基于已验证证据生成优化方案</button>
      </div>
    </section>

    <section v-if="session?.optimization_plan && session.optimization_decisions" class="panel">
      <div class="panel-heading">
        <div><span class="step-label">步骤 5</span><h2>逐项确认优化方案</h2></div>
        <span class="version-tag">方案 v{{ session.optimization_plan.version }} · 决定账本 v{{ session.optimization_decisions.version }}</span>
      </div>
      <p class="section-description">Agent 只能提出修改；每项决定由你提交，全部解决后才能锁定完整方案并生成简历。</p>
      <button v-if="!session.optimization_decisions.locked" class="secondary-button" :disabled="busy" @click="acceptBatchEligible">接受全部可批量的低风险动作</button>
      <div class="plan-list">
        <article v-for="action in session.optimization_plan.actions" :key="action.change_id" class="plan-card">
          <div class="card-meta">
            <span>{{ action.change_type }}</span><span>优先级 {{ action.priority }}/5</span><span>风险 {{ action.truthfulness_risk }}</span><span>{{ action.confirmation_mode === 'item_required' ? '必须逐项确认' : '可批量确认' }}</span>
          </div>
          <h3>{{ action.proposed_direction }}</h3>
          <div class="before-after"><div><small>原文</small><p>{{ action.original_text ?? '无原文' }}</p></div><div><small>推荐写法</small><p>{{ action.proposed_text ?? '这是能力缺口行动，不写入简历' }}</p></div></div>
          <p><strong>预期作用：</strong>{{ action.expected_benefit }}</p>
          <p><strong>保留约束：</strong>{{ action.preserve_constraints.join('、') }}</p>
          <p><strong>要求：</strong>{{ action.related_requirement_ids.join('、') }}</p>
          <p><strong>证据：</strong>{{ action.supporting_evidence_ids.join('、') || '无；不能作为简历事实执行' }}</p>
          <div v-if="!session.optimization_decisions.locked" class="decision-control">
            <label><span>你的决定</span>
              <select v-model="decisionDrafts[action.change_id].kind" :disabled="busy">
                <option value="" disabled>请选择</option>
                <option v-for="option in decisionOptions" :key="option.value" :value="option.value" :disabled="option.value === 'keep_original' && !action.original_text">{{ option.label }}</option>
              </select>
            </label>
            <label v-if="decisionDrafts[action.change_id].kind === 'accepted_with_edit'"><span>选择仍在来源白名单内的文本</span>
              <select v-model="decisionDrafts[action.change_id].editedText" :disabled="busy">
                <option value="" disabled>请选择</option><option v-for="choice in safeEditChoices(action)" :key="choice" :value="choice">{{ choice }}</option>
              </select>
            </label>
          </div>
          <div v-else class="confirmed-banner">已锁定决定：{{ latestDecision(action.change_id) }}</div>
        </article>
      </div>
      <div v-if="!session.optimization_decisions.locked" class="button-row">
        <button class="secondary-button" :disabled="!canSaveDecisionChanges" @click="saveOptimizationDecisions">保存新增或修改的决定</button>
        <button class="primary-button" :disabled="!canLockPlan" @click="lockPlan">锁定完整方案版本</button>
      </div>
      <button v-else-if="!currentDraft" class="primary-button" :disabled="busy" @click="generateResume">按锁定方案生成工作草稿</button>
    </section>

    <section v-if="currentDraft" class="panel final-panel">
      <div class="panel-heading">
        <div><span class="step-label">步骤 6</span><h2>生成、独立评审与最终输出</h2></div>
        <span class="version-tag">草稿 v{{ currentDraft.version }}{{ currentDraft.repair_attempt ? ' · 已自动返修一次' : '' }}</span>
      </div>
      <p class="section-description">这是可修改的工作草稿。Reviewer 通过只代表系统门禁通过；只有你再次核对并确认当前文字，系统才会创建不可变的 ApprovedResumeVersion。</p>
      <div class="claim-editor-list">
        <article v-for="claim in currentDraft.claims" :key="claim.final_claim_id" class="claim-editor-card">
          <div class="claim-editor-meta">
            <strong>{{ claim.final_claim_id }}</strong>
            <span>{{ claim.truthfulness_status }} · 来源 {{ claim.source_evidence.map(source => source.source_id).join('、') }}</span>
          </div>
          <textarea v-model="claimEditDrafts[claim.final_claim_id]" rows="4" :disabled="busy" />
        </article>
      </div>
      <p class="invalidation-tip">保存任何文字变化都会创建子草稿，并清空旧 Reviewer、应答包和正式输出资格。当前确定性 Mock 只接受来源白名单内的安全文字；超出范围的改写会要求返回证据或优化方案重新确认。</p>
      <button class="secondary-button" :disabled="busy || !hasClaimEdits" @click="saveManualResumeEdits">保存文字修改为新草稿</button>
      <button v-if="session?.stage === 'resume_generation' && session.run_status === 'ready' && !session.review_reports.length" class="primary-button" :disabled="busy || hasClaimEdits" @click="reviewResume">锁定当前文字并开始独立评审</button>

      <div v-if="latestReview" class="review-block">
        <h3>独立评审：第 {{ latestReview.review_attempt }} 次</h3>
        <div class="metric-grid">
          <div><span>来源可追溯</span><strong>{{ percent(latestReview.rule_metrics.traceable_claim_ratio) }}</strong></div>
          <div><span>核心要求覆盖</span><strong>{{ percent(latestReview.rule_metrics.core_requirement_coverage) }}</strong></div>
          <div><span>高权重覆盖</span><strong>{{ percent(latestReview.rule_metrics.high_weight_requirement_coverage) }}</strong></div>
        </div>
        <div v-if="session?.coverage_score" class="coverage-score-panel">
          <div class="approved-heading">
            <div><span class="eyebrow">OPTIMIZED COVERAGE</span><h3>优化后覆盖分 {{ session.coverage_score.value }}</h3></div>
            <span class="version-tag">策略 {{ session.coverage_score.policy_version }}</span>
          </div>
          <div class="metric-grid">
            <div v-for="item in session.coverage_score.contributions" :key="item.component">
              <span>{{ coverageComponentLabel(item.component) }} · 权重 {{ percent(item.weight) }}</span>
              <strong>{{ percent(item.raw_value) }} / {{ item.weighted_points }} 分</strong>
            </div>
          </div>
          <p class="score-explanation">{{ session.coverage_score.explanation }}</p>
          <ul v-if="session.coverage_score.warnings.length" class="warning-list">
            <li v-for="warning in session.coverage_score.warnings" :key="warning">{{ warning }}</li>
          </ul>
        </div>
        <article v-for="finding in latestReview.findings" :key="finding.finding_id" :class="['finding-card', finding.severity]">
          <strong>{{ finding.severity.toUpperCase() }} · {{ finding.rubric }}</strong><p>{{ finding.message }}</p><blockquote>{{ finding.anchored_text }}</blockquote><small>{{ finding.suggested_fix }}</small>
        </article>
        <div v-if="!latestReview.findings.length" class="confirmed-banner">没有发现阻断或质量问题。</div>
        <div v-if="session?.run_status === 'waiting_user' && !canConfirmFinalText" class="invalidation-tip">存在不能安全自动修复的 Major，需要返回证据或优化方案人工处理；系统没有继续生成正式输出。</div>
        <div v-if="session?.run_status === 'blocked'" class="error-card">评审进入阻断或人工接管，系统失败关闭，没有批准当前草稿。</div>
        <div v-if="canConfirmFinalText" class="final-confirmation-card">
          <strong>Reviewer 已通过，但还不是用户批准</strong>
          <p>请再次阅读上方当前草稿。这个确认绑定草稿 v{{ currentDraft.version }}、评审 {{ latestReview.review_id }} 和覆盖分 {{ session?.coverage_score?.coverage_score_id }}{{ currentDefensePack ? '，并绑定当前应答包' : '' }}；文字一旦变化就自动失效。</p>
          <div v-if="!currentDefensePack" class="invalidation-tip">
            <strong>应答包尚未成功生成，但简历 Reviewer 通过仍然有效。</strong>
            <p>你可以先重试；也可以明确接受“正式简历已完成、应答包缺失”的安全不完整输出，系统不会把应答包标记为完成。</p>
            <button class="secondary-button" :disabled="busy" @click="retryCurrentDefensePack">重试生成应答包</button>
            <label class="checkbox-line"><input v-model="missingDefensePackAccepted" type="checkbox" :disabled="busy"> 我接受本次正式输出不包含面试应答包</label>
          </div>
          <label class="checkbox-line"><input v-model="finalTextConfirmed" type="checkbox" :disabled="busy"> 我已核对并确认当前全部文字可作为正式版本</label>
          <button class="primary-button" :disabled="busy || !finalTextConfirmed || (!currentDefensePack && !missingDefensePackAccepted)" @click="approveFinalText">确认当前文字并创建正式版本</button>
        </div>
      </div>

      <div class="pdf-export-card">
        <h3>文字层 A4 PDF</h3>
        <p>字号、行距和页边距只影响版面，不改变内容版本或 Reviewer 结论。输出为单栏可选择、可搜索文字，不使用截图式 PDF。</p>
        <div class="pdf-setting-grid">
          <label><span>字号（pt）</span><input v-model.number="pdfSettings.font_size_pt" type="number" min="9" max="14" step="0.5"></label>
          <label><span>行距</span><input v-model.number="pdfSettings.line_spacing" type="number" min="1.1" max="1.8" step="0.05"></label>
          <label><span>上边距（pt）</span><input v-model.number="pdfSettings.margin_top_pt" type="number" min="24" max="90"></label>
          <label><span>右边距（pt）</span><input v-model.number="pdfSettings.margin_right_pt" type="number" min="24" max="90"></label>
          <label><span>下边距（pt）</span><input v-model.number="pdfSettings.margin_bottom_pt" type="number" min="24" max="90"></label>
          <label><span>左边距（pt）</span><input v-model.number="pdfSettings.margin_left_pt" type="number" min="24" max="90"></label>
        </div>
        <button v-if="session?.final_output && session.approved_resume_version" class="primary-button" :disabled="busy" @click="downloadResumePdf('formal')">导出绑定批准版本的正式 PDF</button>
        <template v-else>
          <label class="checkbox-line"><input v-model="unreviewedExportAcknowledged" type="checkbox" :disabled="busy || session?.run_status === 'blocked'"> 我理解此文件会标记“未复审”，不能称为 Agent 验证版本</label>
          <button class="secondary-button" :disabled="busy || !unreviewedExportAcknowledged || session?.run_status === 'blocked'" @click="downloadResumePdf('unreviewed')">导出带明确标记的未复审草稿 PDF</button>
        </template>
      </div>

      <div v-if="session?.final_output && session.approved_resume_version" class="approved-output">
        <div class="approved-heading"><div><span class="eyebrow">FINAL OUTPUT</span><h3>正式批准版本</h3></div><span class="success-pill">已完成</span></div>
        <p>批准版本 {{ session.approved_resume_version.approved_version_id }}，绑定评审 {{ session.approved_resume_version.review_id }}。</p>
        <p v-if="!session.final_output.complete" class="invalidation-tip">{{ session.final_output.incomplete_reason }}</p>

        <h3>三阶段诊断</h3>
        <div class="score-grid">
          <div class="score-card"><span>原始匹配分</span><strong>{{ session.initial_score?.single_value_allowed ? session.initial_score.value : '评估不完整' }}</strong></div>
          <div class="score-card"><span>补证据后匹配分</span><strong>{{ session.clarified_score?.single_value_allowed ? session.clarified_score.value : '评估不完整' }}</strong></div>
          <div class="score-card primary-score"><span>优化后覆盖分</span><strong>{{ session.coverage_score?.single_value_allowed ? session.coverage_score.value : '评估不完整' }}</strong></div>
        </div>
        <p v-if="session.coverage_score" class="score-explanation">
          最终分绑定 {{ session.coverage_score.review_id }}，评估覆盖率 {{ percent(session.coverage_score.evaluation_coverage) }}，
          区间 {{ session.coverage_score.uncertainty_lower }}–{{ session.coverage_score.uncertainty_upper }}。
        </p>

        <h3>优化前后对比</h3>
        <div class="comparison-list">
          <article v-for="record in currentDraft.modification_records" :key="record.change_id">
            <strong>{{ record.executed ? '已执行' : '未执行' }} · {{ record.change_id }}</strong>
            <p>{{ record.before_text ?? '无原文' }} → {{ record.after_text ?? '未写入简历' }}</p><small>{{ record.reason }}</small>
          </article>
        </div>

        <template v-if="gapActions.length">
          <h3>不能靠文案解决的能力缺口</h3>
          <ul><li v-for="action in gapActions" :key="action.change_id">{{ action.proposed_direction }}：{{ action.expected_benefit }}</li></ul>
        </template>

        <h3>面试应答包</h3>
        <p v-if="!currentDefensePack">本次正式输出没有应答包；系统没有伪造完成状态。</p>
        <p v-if="currentDefensePack?.zero_item_reason">{{ currentDefensePack.zero_item_reason }}</p>
        <div class="defense-list">
          <details v-for="item in currentDefensePack?.items" :key="item.defense_item_id">
            <summary>关键经历 {{ item.final_claim_id }}</summary>
            <p><strong>30 秒回答：</strong>{{ item.answer_30_seconds }}</p><p><strong>90 秒回答：</strong>{{ item.answer_90_seconds }}</p>
            <p><strong>高频追问：</strong>{{ item.frequent_follow_ups.join('；') }}</p><p><strong>不应越界：</strong>{{ item.do_not_overstate.join('；') }}</p>
            <small>来源：{{ item.source_ids.join('、') }}</small>
          </details>
        </div>
      </div>
    </section>

    <section v-if="session" class="diagnostics">
      <div class="diagnostic-heading">
        <h2>运行轨迹</h2>
        <span>工具调用 {{ session.budget.tool_calls }} · 模型调用 {{ session.budget.model_calls }} · 估算费用 ¥{{ session.budget.estimated_cost_yuan.toFixed(2) }}</span>
      </div>
      <ol><li v-for="event in session.trace" :key="event.sequence"><time>{{ formatTime(event.created_at) }}</time><span :class="['trace-status', event.status]">{{ event.status }}</span><div><strong>{{ event.tool ?? event.stage }}</strong><p>{{ event.message }}</p></div></li></ol>
    </section>
  </main>
</template>

<style scoped lang="scss">
.agent-page { width: min(1180px, calc(100% - 32px)); margin: 0 auto; padding: 28px 0 64px; }
.agent-header { display: grid; grid-template-columns: 170px 1fr auto; align-items: start; gap: 24px; margin-bottom: 24px; h1 { margin: 4px 0 6px; font-size: 30px; } p { color: var(--color-text-light); } }
.back-link { color: var(--color-primary); font-weight: 600; padding-top: 6px; }
.eyebrow, .step-label { color: var(--color-primary); font-size: 12px; font-weight: 700; letter-spacing: .08em; }
.session-state { display: grid; gap: 4px; padding: 12px 16px; border: 1px solid var(--color-border); border-radius: var(--radius); background: #fff; color: var(--color-text-light); font-size: 12px; }
.safety-notice { padding: 14px 18px; margin-bottom: 22px; border: 1px solid #f4c86a; border-radius: var(--radius); background: #fff8e7; color: #7a4d00; }
.provider-setup-panel { margin-bottom: 22px; padding: 20px; border: 1px solid #9fb3d8; border-radius: 10px; background: #f8faff; } .provider-setup-heading { display: flex; justify-content: space-between; gap: 16px; } .provider-setup-heading h2 { margin: 4px 0; font-size: 20px; } .provider-setup-heading p { color: var(--color-text-light); } .provider-status { align-self: flex-start; flex: 0 0 auto; padding: 5px 10px; border-radius: 999px; background: #fff4dc; color: #805000; font-size: 12px; } .provider-status.ready { background: #e6f6ec; color: #176b38; } .provider-error { margin: 14px 0; padding: 10px 12px; border-radius: 6px; background: #fff0f0; color: #a22828; } .provider-facts { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 16px 0; } .provider-facts > div { display: grid; gap: 4px; padding: 11px; border-radius: 7px; background: #fff; } .provider-facts span { color: var(--color-text-light); font-size: 12px; } .configured-provider, .provider-consent-box, .provider-config-form { display: grid; gap: 8px; margin-top: 14px; padding: 14px; border: 1px solid var(--color-border); border-radius: 8px; background: #fff; } .configured-provider code { overflow-wrap: anywhere; } .provider-config-form summary { cursor: pointer; font-weight: 700; } .provider-field-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 10px; } .provider-field-grid label > span { display: block; margin-bottom: 7px; font-weight: 600; } .provider-consent-box h3 { margin-bottom: 4px; } .provider-consent-box p { color: var(--color-text-light); } .policy-links { display: flex; flex-wrap: wrap; gap: 10px; } .policy-links a { color: var(--color-primary); font-size: 12px; } .consent-granted { padding: 12px; border-radius: 7px; background: #eaf8ef; } .provider-smoke-box { display: grid; gap: 9px; margin-top: 12px; padding: 14px; border: 1px solid #d8b56c; border-radius: 8px; background: #fffaf0; } .smoke-preview { display: grid; gap: 6px; padding: 12px; border-left: 4px solid #c98700; background: #fff; } .smoke-final-confirm { margin-top: 6px; font-weight: 700; } .smoke-result { display: grid; gap: 3px; padding: 10px 12px; border-radius: 7px; } .smoke-result.succeeded { background: #eaf8ef; color: #176b38; } .smoke-result.failed { background: #fff0f0; color: #a22828; } .provider-eval-box { display: grid; gap: 9px; margin-top: 12px; padding: 14px; border: 1px solid #8fa8d8; border-radius: 8px; background: #f5f8ff; } .eval-preview { display: grid; gap: 6px; padding: 12px; border-left: 4px solid #315ca8; background: #fff; } .eval-preview code { overflow-wrap: anywhere; } .eval-final-confirm { margin-top: 6px; font-weight: 700; } .eval-result { display: grid; gap: 3px; padding: 10px 12px; border-radius: 7px; } .eval-result.pass { background: #eaf8ef; color: #176b38; } .eval-result.fail, .eval-result.not_evaluated { background: #fff0f0; color: #a22828; } .eval-case-list { display: grid; gap: 8px; margin-top: 8px; padding-left: 0; list-style: none; } .eval-case-list li { display: grid; gap: 2px; padding: 8px; border: 1px solid currentColor; border-radius: 6px; background: rgba(255, 255, 255, 0.65); } .canary-payload-preview { max-height: 320px; margin: 8px 0 0; overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere; padding: 10px; border: 1px solid currentColor; border-radius: 6px; background: rgba(255, 255, 255, 0.8); font-size: 12px; line-height: 1.5; } .provider-delete-row { margin-top: 10px; padding-top: 12px; border-top: 1px solid var(--color-border); }
.persistence-panel { margin-bottom: 22px; padding: 18px; border: 1px solid #b8c8e5; border-radius: 10px; background: #f8faff; } .persistence-heading { display: flex; justify-content: space-between; gap: 16px; } .persistence-heading h2 { margin: 4px 0; font-size: 18px; } .persistence-heading p { color: var(--color-text-light); } .persistence-ack { margin-bottom: 10px !important; } .saved-state { align-self: center; color: #176b38; }
.saved-project-list { display: grid; gap: 8px; margin-top: 14px; } .saved-project-list article { display: flex; align-items: center; justify-content: space-between; gap: 14px; padding: 11px 12px; border: 1px solid var(--color-border); border-radius: 7px; background: #fff; } .saved-project-list p, .saved-project-list small { color: var(--color-text-light); } .saved-project-list .missing-key { color: #a22828; }
.steps { display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-bottom: 22px; }
.step { display: flex; align-items: center; gap: 8px; padding: 10px 6px; border-bottom: 3px solid var(--color-border); color: var(--color-text-light); span { display: grid; place-items: center; width: 26px; height: 26px; flex: 0 0 auto; border-radius: 50%; background: #e5e7eb; font-weight: 700; } p { font-size: 12px; } &.active { border-color: var(--color-primary); color: var(--color-text); } &.active span { background: var(--color-primary); color: #fff; } }
.panel, .diagnostics, .error-card { margin-bottom: 20px; padding: 24px; border: 1px solid var(--color-border); border-radius: 12px; background: #fff; box-shadow: var(--shadow); }
.error-card { border-color: #ef9a9a; background: #fff5f5; color: #a51d1d; }
.panel-heading, .diagnostic-heading, .requirement-title, .match-row, .approved-heading { display: flex; align-items: center; justify-content: space-between; gap: 16px; }
.panel-heading { margin-bottom: 18px; } .panel-heading h2, .diagnostic-heading h2 { font-size: 21px; }
.version-tag, .success-pill, .card-meta span { padding: 4px 9px; border-radius: 999px; background: #edf4ff; color: var(--color-primary); font-size: 12px; }
.success-pill { background: #e6f6ec; color: #176b38; }
.section-description, .invalidation-tip, .score-explanation { color: var(--color-text-light); margin-bottom: 16px; }
.invalidation-tip { padding: 10px 12px; border-radius: 6px; background: #fff8e7; }
.material-grid, .before-after { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
.material-grid label > span, .answer-grid label > span, .decision-control label > span { display: block; margin-bottom: 7px; font-weight: 600; }
.material-field { min-width: 0; }
.file-picker { display: block; margin-top: 10px; padding: 10px 12px; border: 1px dashed #aab7cb; border-radius: 7px; background: #f8faff; } .file-picker > span { color: #49617d; font-size: 12px; } .file-picker input { padding: 0; border: 0; background: transparent; }
.file-preview-card { display: grid; gap: 10px; margin-top: 10px; padding: 12px; border: 1px solid #b8c8e5; border-radius: 8px; background: #fbfcff; } .file-preview-meta { display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; } .file-preview-meta span { color: var(--color-text-light); font-size: 12px; } .file-preview-card pre { max-height: 240px; padding: 10px; overflow: auto; white-space: pre-wrap; word-break: break-word; border-radius: 6px; background: #f1f4f9; font-family: inherit; } .file-warning { color: #8a5400; }
.upload-boundary { margin: -8px 0 16px; color: var(--color-text-light); font-size: 12px; }
textarea, input, select { width: 100%; padding: 10px 12px; border: 1px solid #cfd5df; border-radius: 7px; background: #fff; line-height: 1.5; &:focus { outline: 2px solid #bfd2ff; border-color: var(--color-primary); } }
textarea { resize: vertical; }
.acknowledgement { display: flex; gap: 9px; align-items: flex-start; margin: 16px 0; color: #6a4600; } .acknowledgement input { width: auto; margin-top: 4px; }
.primary-button, .secondary-button { padding: 10px 18px; border-radius: 7px; font-weight: 700; &:disabled { cursor: not-allowed; opacity: .5; } }
.primary-button { border: 0; background: var(--color-primary); color: #fff; }
.secondary-button { border: 1px solid #9fb3d8; background: #fff; color: #2452a0; }
.danger-button { padding: 10px 18px; border: 1px solid #d89191; border-radius: 7px; background: #fff; color: #a22828; font-weight: 700; &:disabled { cursor: not-allowed; opacity: .5; } }
.button-row { display: flex; gap: 10px; flex-wrap: wrap; }
.requirement-list, .match-list, .question-list, .plan-list, .comparison-list, .defense-list { display: grid; gap: 12px; margin-bottom: 18px; }
.requirement-card, .question-card, .plan-card { padding: 16px; border: 1px solid var(--color-border); border-radius: 8px; }
.requirement-title { justify-content: flex-start; } .requirement-title span { padding: 2px 7px; border-radius: 4px; background: #f1f3f6; color: var(--color-text-light); font-size: 12px; }
.requirement-card p, .match-row p, .question-card p, .plan-card p { margin: 8px 0; color: var(--color-text-light); }
blockquote { padding: 9px 12px; border-left: 3px solid #91aff1; background: #f7f9fd; }
.requirement-card small { display: block; margin-top: 5px; color: #8a93a3; }
.confirmed-banner { padding: 10px 12px; border-radius: 6px; background: #eaf8ef; color: #1c6b39; }
.score-grid, .metric-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 14px 0; }
.score-card, .metric-grid > div { display: grid; gap: 5px; padding: 18px; border-radius: 9px; background: #f4f6f9; } .score-card span, .metric-grid span { color: var(--color-text-light); } .score-card strong, .metric-grid strong { font-size: 26px; } .primary-score { background: #edf4ff; color: #1546a0; }
.match-row { padding: 13px 4px; border-bottom: 1px solid var(--color-border); } .match-detail { flex: 1; min-width: 0; }
.evidence-source { margin-top: 10px; } .evidence-source > span { color: #49617d; font-size: 12px; font-weight: 700; } .evidence-source blockquote { margin-top: 4px; } .evidence-source small { color: #8a93a3; }
.missing-evidence { margin-top: 9px; color: #9a5b00; font-size: 12px; } .score-contribution { display: block; margin-top: 8px; color: #617086; }
.match-status { flex: 0 0 auto; padding: 4px 9px; border-radius: 999px; background: #f1f3f6; } .match-status.satisfied { background: #e6f6ec; color: #176b38; } .match-status.partial, .match-status.clue { background: #fff4dc; color: #805000; } .match-status.no_evidence { background: #fdecec; color: #a22828; }
.card-meta { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
.question-card h3, .plan-card h3, .review-block h3, .approved-output h3 { margin: 10px 0; }
.question-card details, .defense-list details { padding: 10px 12px; margin: 10px 0; border: 1px solid var(--color-border); border-radius: 7px; }
.question-card summary, .defense-list summary { cursor: pointer; font-weight: 700; }
.question-card ul { margin: 8px 0 0 20px; color: var(--color-text-light); }
.answer-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 14px; } .full-field { grid-column: 1 / -1; }
.truth-reminder { padding: 9px 12px; background: #fff8e7; color: #7a4d00 !important; border-radius: 6px; }
.completion-block { display: grid; gap: 12px; }
.before-after { margin: 12px 0; } .before-after > div { padding: 12px; border-radius: 7px; background: #f7f9fd; } .before-after small { color: #617086; }
.decision-control { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; padding-top: 12px; border-top: 1px solid var(--color-border); }
.resume-preview { padding: 18px; overflow-x: auto; white-space: pre-wrap; border-radius: 8px; background: #172033; color: #eff4ff; line-height: 1.8; }
.claim-editor-list { display: grid; gap: 12px; margin-bottom: 14px; }
.claim-editor-card { padding: 14px; border: 1px solid var(--color-border); border-radius: 8px; background: #f8faff; }
.claim-editor-card textarea { width: 100%; margin-top: 10px; padding: 11px; border: 1px solid var(--color-border); border-radius: 6px; resize: vertical; font: inherit; line-height: 1.6; background: #fff; }
.claim-editor-meta { display: flex; justify-content: space-between; gap: 12px; color: var(--color-text-light); font-size: 12px; }
.final-confirmation-card, .pdf-export-card { display: grid; gap: 12px; margin-top: 18px; padding: 16px; border: 1px solid #9fc5a9; border-radius: 8px; background: #f3fbf5; }
.pdf-export-card { border-color: #b8c8e5; background: #f8faff; }
.pdf-export-card h3, .pdf-export-card p, .final-confirmation-card p { margin: 0; }
.pdf-setting-grid { display: grid; grid-template-columns: repeat(3, minmax(130px, 1fr)); gap: 10px; }
.pdf-setting-grid label { display: grid; gap: 5px; color: var(--color-text-light); font-size: 12px; }
.pdf-setting-grid input { width: 100%; padding: 8px; border: 1px solid var(--color-border); border-radius: 6px; background: #fff; }
.checkbox-line { display: flex; align-items: flex-start; gap: 8px; color: var(--color-text); }
.review-block, .approved-output { margin-top: 18px; padding-top: 18px; border-top: 1px solid var(--color-border); }
.finding-card { margin: 10px 0; padding: 12px; border-left: 4px solid #e5a339; background: #fff9ed; } .finding-card.blocker, .finding-card.major { border-color: #d63c3c; background: #fff3f3; }
.approved-output { padding: 20px; border: 1px solid #8bc9a2; border-radius: 10px; background: #fbfffc; }
.comparison-list article { padding: 12px; border-bottom: 1px solid var(--color-border); } .comparison-list small { color: #617086; }
.diagnostic-heading { margin-bottom: 16px; } .diagnostic-heading span { color: var(--color-text-light); font-size: 12px; }
.diagnostics ol { list-style: none; display: grid; gap: 10px; } .diagnostics li { display: grid; grid-template-columns: 70px 92px 1fr; gap: 10px; align-items: start; } .diagnostics time { color: #8a93a3; font-size: 12px; }
.trace-status { text-align: center; padding: 2px 6px; border-radius: 4px; background: #f1f3f6; font-size: 11px; } .trace-status.succeeded { background: #e6f6ec; color: #176b38; } .trace-status.failed { background: #fdecec; color: #a22828; } .diagnostics li p { color: var(--color-text-light); }
@media (max-width: 900px) { .steps { grid-template-columns: repeat(3, 1fr); } .agent-header { grid-template-columns: 1fr; } }
@media (max-width: 680px) { .session-state { grid-template-columns: repeat(3, 1fr); } .material-grid, .before-after, .score-grid, .metric-grid, .answer-grid, .decision-control, .provider-facts, .provider-field-grid { grid-template-columns: 1fr; } .full-field { grid-column: auto; } .steps { grid-template-columns: repeat(2, 1fr); } .diagnostics li { grid-template-columns: 1fr; } .persistence-heading, .provider-setup-heading, .saved-project-list article { align-items: stretch; flex-direction: column; } }
</style>
