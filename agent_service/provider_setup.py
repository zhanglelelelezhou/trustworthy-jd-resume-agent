from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal, TypeAlias

from pydantic import Field

from evals.six_step_plan import build_synthetic_six_step_end_to_end_plan

from .bailian_provider import (
    BAILIAN_PROVIDER_ID,
    BailianCertificationProfile,
    BailianProviderAdapter,
    validate_bailian_workspace_api_key,
)
from .credential_store import CredentialVault
from .clarification_questions_eval import (
    ClarificationQuestionsEvalWavePreview,
    ClarificationQuestionsEvalWaveResult,
    ClarificationQuestionsLiveEvalService,
    RunClarificationQuestionsEvalWaveRequest,
)
from .component_certification import (
    ComponentCertificationAudit,
    build_component_certification_audit,
)
from .domain import BusinessStage, StrictModel
from .errors import AgentServiceError, PersistenceError
from .eval_ledger import (
    EvalLedgerProtocol,
    SqliteEvalLedger,
    provider_binding_sha256,
)
from .eval_state_artifact import EncryptedEvalStateArtifactStore
from .extract_requirements_eval import (
    EvalProviderSnapshot,
    ExtractRequirementsEvalWavePreview,
    ExtractRequirementsEvalWaveResult,
    ExtractRequirementsLiveEvalService,
    RunExtractRequirementsEvalWaveRequest,
)
from .match_requirements_eval import (
    MatchRequirementsEvalWavePreview,
    MatchRequirementsEvalWaveResult,
    MatchRequirementsLiveEvalService,
    RunMatchRequirementsEvalWaveRequest,
)
from .optimization_plan_eval import (
    OptimizationPlanEvalPreview,
    OptimizationPlanEvalWaveResult,
    OptimizationPlanLiveEvalService,
    RunOptimizationPlanEvalWaveRequest,
)
from .privacy_gateway import (
    BudgetAccount,
    BudgetManager,
    BudgetScope,
    ConsentRegistry,
    GatewayCallRequest,
    LocalIdentityVault,
    ModelExecutionKind,
    OutboundField,
    OutboundPrivacyGateway,
    PrivacyDataClass,
    ProviderConsentRecord,
)
from .resume_evidence_eval import (
    ResumeEvidenceEvalWavePreview,
    ResumeEvidenceEvalWaveResult,
    ResumeEvidenceLiveEvalService,
    RunResumeEvidenceEvalWaveRequest,
)
from .reviewer_eval import (
    ReviewerEvalPreview,
    ReviewerEvalWaveResult,
    ReviewerLiveEvalService,
    RunReviewerEvalWaveRequest,
)
from .recovery_drill import (
    SyntheticSixStepRecoveryDrillResult,
    run_synthetic_six_step_recovery_drill as execute_synthetic_six_step_recovery_drill,
)
from .single_case_executor import (
    SyntheticSingleCaseExecutorDrillResult,
    run_synthetic_single_case_executor_drill as execute_single_case_executor_drill,
)
from .execution_control import (
    SyntheticNodeExecutionControlDrillResult,
    run_synthetic_node_execution_control_drill as execute_node_execution_control_drill,
)
from .node_transaction import (
    SyntheticNodeTransactionDrillResult,
    run_synthetic_node_transaction_drill as execute_node_transaction_drill,
)
from .single_node_canary import (
    SingleNodeCanaryPreview,
    build_single_node_canary_preview,
)
from .single_node_canary_execution import (
    RunSingleNodeCanaryRequest,
    SingleNodeCanaryExecutionPreview,
    SingleNodeCanaryExecutionService,
    SingleNodeCanaryRunResult,
)
from .single_case_six_step_preflight import (
    SingleCaseSixStepLivePreflight,
    build_single_case_six_step_live_preflight,
)
from .single_case_execution_bootstrap import (
    SingleCaseExecutionBootstrapPreview,
    build_single_case_execution_bootstrap_preview,
)
from .single_case_checkpoint_handoff import (
    CommitSingleCaseCheckpointHandoffRequest,
    SingleCaseCheckpointHandoffResult,
    SingleCaseCheckpointHandoffService,
)
from .single_case_next_node_execution import (
    RunSingleCaseNextNodeRequest,
    SingleCaseNextNodeExecutionPreview,
    SingleCaseNextNodeExecutionService,
    SingleCaseNextNodeRunResult,
)
from .single_case_match_node_execution import (
    RunSingleCaseMatchNodeRequest,
    SingleCaseMatchNodeExecutionPreview,
    SingleCaseMatchNodeExecutionService,
    SingleCaseMatchNodeRunResult,
)
from .single_case_score_node_execution import (
    RunSingleCaseScoreNodeRequest,
    SingleCaseScoreNodeExecutionPreview,
    SingleCaseScoreNodeExecutionService,
    SingleCaseScoreNodeRunResult,
)
from .single_case_questions_node_preflight import (
    SingleCaseQuestionsNodePreflight,
    SingleCaseQuestionsNodePreflightService,
)
from .single_case_questions_node_execution import (
    RunSingleCaseQuestionsNodeRequest,
    SingleCaseQuestionsNodeExecutionPreview,
    SingleCaseQuestionsNodeExecutionService,
    SingleCaseQuestionsNodeRunResult,
)
from .single_case_first_answer_preflight import (
    SingleCaseFirstAnswerPreflight,
    SingleCaseFirstAnswerPreflightService,
)
from .six_step_eval import (
    SyntheticSixStepEvalContractPreview,
    build_synthetic_six_step_eval_contract_preview,
)
from .six_step_execution import (
    SyntheticSixStepExecutionEnvelopePreview,
    build_synthetic_six_step_execution_envelope_preview,
)
from .security_events import InMemorySecurityEventLedger
from .targeted_resume_eval import (
    TargetedResumeEvalPreview,
    TargetedResumeEvalWaveResult,
    TargetedResumeLiveEvalService,
    RunTargetedResumeEvalWaveRequest,
)
from .user_evidence_eval import (
    UserEvidenceEvalWavePreview,
    UserEvidenceEvalWaveResult,
    UserEvidenceLiveEvalService,
    RunUserEvidenceEvalWaveRequest,
)


RETENTION_RULE = (
    "百炼服务协议声明仅在提供服务所需的最短时间保留对话数据；"
    "除非客户明确授权，否则不将客户业务数据用于模型训练。"
)

SMOKE_PREVIEW_TTL = timedelta(minutes=10)
SMOKE_MAX_OUTPUT_TOKENS = 64
SMOKE_COST_CEILING_YUAN = 0.01
SMOKE_EVAL_BUDGET_ACCOUNT_ID = "bailian-synthetic-smoke-eval"
SMOKE_OUTPUT_MARKER = "M4_2B_SYNTHETIC_OK"
SMOKE_SYNTHETIC_CASE_ID = "m4.2b-built-in-synthetic-v1"
SMOKE_SESSION_ID = "provider-certification-session"

AdapterFactory: TypeAlias = Callable[
    [BailianCertificationProfile, CredentialVault],
    BailianProviderAdapter,
]


@dataclass(frozen=True)
class _PreparedBailianSmoke:
    preview_token: str
    expires_at: datetime
    configuration_version: int
    workspace_id: str
    endpoint: str
    model_snapshot: str
    consent_id: str
    privacy_policy_version: str
    price_version: str


class ProviderPolicySource(StrictModel):
    title: str = Field(min_length=1)
    url: str = Field(min_length=1)


class BailianSmokeResult(StrictModel):
    attempt_id: str = Field(min_length=1)
    status: Literal["succeeded", "failed"]
    completed_at: datetime
    endpoint: str = Field(min_length=1)
    model_snapshot: str = Field(min_length=1)
    provider_request_id: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    actual_cost_yuan: float | None = Field(default=None, ge=0)
    output_marker: Literal[SMOKE_OUTPUT_MARKER] | None = None
    failure_code: str | None = None


class BailianSmokePreview(StrictModel):
    preview_token: str = Field(min_length=32)
    expires_at: datetime
    provider_id: Literal[BAILIAN_PROVIDER_ID] = BAILIAN_PROVIDER_ID
    endpoint: str = Field(min_length=1)
    model_snapshot: str = Field(min_length=1)
    consent_id: str = Field(min_length=1)
    purpose: Literal["model_eval_runner"] = "model_eval_runner"
    data_categories: list[PrivacyDataClass]
    synthetic_case_id: Literal[SMOKE_SYNTHETIC_CASE_ID] = SMOKE_SYNTHETIC_CASE_ID
    max_output_tokens: Literal[SMOKE_MAX_OUTPUT_TOKENS] = SMOKE_MAX_OUTPUT_TOKENS
    cost_ceiling_yuan: Literal[SMOKE_COST_CEILING_YUAN] = SMOKE_COST_CEILING_YUAN
    privacy_policy_version: str = Field(min_length=1)
    price_version: str = Field(min_length=1)
    network_called: Literal[False] = False


class RunBailianSmokeRequest(StrictModel):
    preview_token: str = Field(min_length=32)
    endpoint: str = Field(min_length=1)
    model_snapshot: str = Field(min_length=1)
    consent_id: str = Field(min_length=1)
    privacy_policy_version: str = Field(min_length=1)
    price_version: str = Field(min_length=1)
    confirm_single_billable_synthetic_call: Literal[True]
    confirm_no_real_material: Literal[True]
    confirm_cost_ceiling: Literal[True]


class BailianSetupStatus(StrictModel):
    provider_id: Literal[BAILIAN_PROVIDER_ID] = BAILIAN_PROVIDER_ID
    provider_name: Literal["阿里云百炼（自研千问）"] = "阿里云百炼（自研千问）"
    region: Literal["cn-beijing"] = "cn-beijing"
    workspace_id: str | None = None
    endpoint: str | None = None
    model_snapshot: str
    adapter_version: str
    certification_level: Literal[
        "policy-reviewed-adapter-mock-only",
        "synthetic-live-smoke-verified",
        "extract-requirements-live-eval-passed",
        "resume-evidence-live-eval-passed",
        "match-requirements-live-eval-passed",
        "clarification-questions-live-eval-passed",
        "user-evidence-live-eval-passed",
        "optimization-plan-live-eval-passed",
        "targeted-resume-live-eval-passed",
        "reviewer-defense-live-eval-passed",
        "nine-tool-component-eval-passed",
    ]
    api_key_configured: bool
    configuration_complete: bool
    consent_granted: bool
    consent_id: str | None = None
    consent_granted_at: datetime | None = None
    allowed_purpose: Literal["model_eval_runner"] = "model_eval_runner"
    allowed_data_classes: list[PrivacyDataClass]
    training_use_disabled: Literal[True] = True
    retention_rule: str
    privacy_policy_version: str
    price_version: str
    reviewed_at: str
    live_smoke_available: bool
    last_smoke_result: BailianSmokeResult | None = None
    live_extract_requirements_eval_available: bool
    last_extract_requirements_eval: ExtractRequirementsEvalWaveResult | None = None
    live_resume_evidence_eval_available: bool
    last_resume_evidence_eval: ResumeEvidenceEvalWaveResult | None = None
    live_match_requirements_eval_available: bool
    last_match_requirements_eval: MatchRequirementsEvalWaveResult | None = None
    live_clarification_questions_eval_available: bool
    last_clarification_questions_eval: (
        ClarificationQuestionsEvalWaveResult | None
    ) = None
    user_evidence_eval_preview_available: bool
    last_user_evidence_eval: UserEvidenceEvalWaveResult | None = None
    optimization_plan_eval_preview_available: bool
    last_optimization_plan_eval: (
        OptimizationPlanEvalWaveResult | None
    ) = None
    targeted_resume_eval_preview_available: bool
    last_targeted_resume_eval: TargetedResumeEvalWaveResult | None = None
    reviewer_eval_preview_available: bool
    last_reviewer_eval: ReviewerEvalWaveResult | None = None
    component_certification: ComponentCertificationAudit
    six_step_eval_contract_preview_available: bool
    six_step_execution_envelope_preview_available: bool
    six_step_recovery_drill_available: bool
    six_step_single_case_executor_drill_available: bool
    six_step_node_execution_control_drill_available: bool
    six_step_node_transaction_drill_available: bool
    six_step_single_node_canary_preview_available: bool
    single_node_canary_execution_available: bool
    last_single_node_canary_result: SingleNodeCanaryRunResult | None = None
    single_case_six_step_preflight_available: bool
    single_case_execution_bootstrap_preview_available: bool
    last_single_case_next_node_result: (
        SingleCaseNextNodeRunResult | None
    ) = None
    single_case_match_node_execution_available: bool
    last_single_case_match_node_result: (
        SingleCaseMatchNodeRunResult | None
    ) = None
    single_case_score_node_execution_available: bool
    last_single_case_score_node_result: (
        SingleCaseScoreNodeRunResult | None
    ) = None
    single_case_questions_node_preflight_available: bool
    single_case_questions_node_execution_available: bool
    last_single_case_questions_node_result: (
        SingleCaseQuestionsNodeRunResult | None
    ) = None
    single_case_first_answer_preflight_available: bool
    eval_ledger_persistent: bool
    eval_ledger_integrity_verified: bool
    eval_budget_spent_yuan: float = Field(ge=0)
    eval_budget_remaining_yuan: float = Field(ge=0)
    real_material_enabled: Literal[False] = False
    official_sources: list[ProviderPolicySource]


class ConfigureBailianRequest(StrictModel):
    workspace_id: str = Field(min_length=1, max_length=63)
    api_key: str = Field(min_length=8, max_length=2_048)
    confirm_beijing_region: Literal[True]
    confirm_pay_as_you_go: Literal[True]
    confirm_self_provided_qwen_only: Literal[True]
    confirm_local_credential_storage: Literal[True]


class GrantBailianConsentRequest(StrictModel):
    endpoint: str = Field(min_length=1)
    privacy_policy_version: str = Field(min_length=1)
    purpose: Literal["model_eval_runner"]
    confirm_synthetic_data_only: Literal[True]
    confirm_data_categories: Literal[True]
    confirm_training_and_retention: Literal[True]
    confirm_provider_endpoint_and_model: Literal[True]


class RevokeBailianConsentRequest(StrictModel):
    confirm_revoke: Literal[True]


class DeleteBailianConfigurationRequest(StrictModel):
    confirm_delete_credentials: Literal[True]


class ProviderSetupService:
    """Owns provider setup and the separately confirmed synthetic-only live smoke."""

    def __init__(
        self,
        *,
        credential_vault: CredentialVault | None = None,
        consent_registry: ConsentRegistry | None = None,
        adapter_factory: AdapterFactory | None = None,
        eval_ledger: EvalLedgerProtocol | None = None,
        canary_artifact_store: EncryptedEvalStateArtifactStore | None = None,
    ) -> None:
        self.credential_vault = credential_vault or CredentialVault()
        self.consent_registry = consent_registry or ConsentRegistry()
        self._adapter_factory = adapter_factory or (
            lambda profile, vault: BailianProviderAdapter(
                profile=profile,
                credential_vault=vault,
            )
        )
        self.eval_ledger = eval_ledger or SqliteEvalLedger(
            budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
        )
        persisted_eval_spend = self.eval_ledger.total_spent_yuan(
            SMOKE_EVAL_BUDGET_ACCOUNT_ID
        )
        persisted_eval_reserved = self.eval_ledger.total_reserved_yuan(
            SMOKE_EVAL_BUDGET_ACCOUNT_ID
        )
        self.budget_manager = BudgetManager()
        self.budget_manager.add_account(
            BudgetAccount(
                account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
                scope=BudgetScope.MODEL_EVAL,
                hard_limit_yuan=100.0,
                spent_yuan=persisted_eval_spend,
                reserved_yuan=persisted_eval_reserved,
            )
        )
        self.audit_ledger = self.eval_ledger
        self.security_event_ledger = InMemorySecurityEventLedger()
        self.identity_vault = LocalIdentityVault()
        self.canary_artifact_store = (
            canary_artifact_store
            or EncryptedEvalStateArtifactStore(vault=self.credential_vault)
        )
        self._active_consent_id: str | None = None
        self._configuration_version = 1
        self._prepared_smokes: dict[str, _PreparedBailianSmoke] = {}
        self._prepared_single_node_canaries: dict[
            str,
            SingleNodeCanaryPreview,
        ] = {}
        self._last_smoke_result: BailianSmokeResult | None = None
        self._single_case_checkpoint_handoff: (
            SingleCaseCheckpointHandoffService | None
        ) = None
        self._lock = threading.RLock()
        self.extract_requirements_eval = ExtractRequirementsLiveEvalService(
            credential_vault=self.credential_vault,
            consent_registry=self.consent_registry,
            budget_manager=self.budget_manager,
            budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
            audit_ledger=self.audit_ledger,
            security_event_ledger=self.security_event_ledger,
            identity_vault=self.identity_vault,
            adapter_factory=self._adapter_factory,
            snapshot_resolver=self._eval_provider_snapshot,
            state_version_resolver=self._resolve_configuration_version,
            provider_binding_resolver=self._eval_provider_binding_sha256,
            eval_ledger=self.eval_ledger,
        )
        self.resume_evidence_eval = ResumeEvidenceLiveEvalService(
            credential_vault=self.credential_vault,
            consent_registry=self.consent_registry,
            budget_manager=self.budget_manager,
            budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
            audit_ledger=self.audit_ledger,
            security_event_ledger=self.security_event_ledger,
            identity_vault=self.identity_vault,
            adapter_factory=self._adapter_factory,
            snapshot_resolver=self._eval_provider_snapshot,
            state_version_resolver=self._resolve_configuration_version,
            provider_binding_resolver=self._eval_provider_binding_sha256,
            eval_ledger=self.eval_ledger,
        )
        self.match_requirements_eval = MatchRequirementsLiveEvalService(
            credential_vault=self.credential_vault,
            consent_registry=self.consent_registry,
            budget_manager=self.budget_manager,
            budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
            audit_ledger=self.audit_ledger,
            security_event_ledger=self.security_event_ledger,
            identity_vault=self.identity_vault,
            adapter_factory=self._adapter_factory,
            snapshot_resolver=self._eval_provider_snapshot,
            state_version_resolver=self._resolve_configuration_version,
            provider_binding_resolver=self._eval_provider_binding_sha256,
            eval_ledger=self.eval_ledger,
        )
        self.clarification_questions_eval = (
            ClarificationQuestionsLiveEvalService(
                credential_vault=self.credential_vault,
                consent_registry=self.consent_registry,
                budget_manager=self.budget_manager,
                budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
                audit_ledger=self.audit_ledger,
                security_event_ledger=self.security_event_ledger,
                identity_vault=self.identity_vault,
                adapter_factory=self._adapter_factory,
                snapshot_resolver=self._eval_provider_snapshot,
                state_version_resolver=(
                    self._resolve_configuration_version
                ),
                provider_binding_resolver=(
                    self._eval_provider_binding_sha256
                ),
                eval_ledger=self.eval_ledger,
            )
        )
        self.user_evidence_eval = UserEvidenceLiveEvalService(
            credential_vault=self.credential_vault,
            consent_registry=self.consent_registry,
            budget_manager=self.budget_manager,
            budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
            audit_ledger=self.audit_ledger,
            security_event_ledger=self.security_event_ledger,
            identity_vault=self.identity_vault,
            adapter_factory=self._adapter_factory,
            snapshot_resolver=self._eval_provider_snapshot,
            state_version_resolver=self._resolve_configuration_version,
            provider_binding_resolver=self._eval_provider_binding_sha256,
            eval_ledger=self.eval_ledger,
        )
        self.optimization_plan_eval = OptimizationPlanLiveEvalService(
            credential_vault=self.credential_vault,
            consent_registry=self.consent_registry,
            snapshot_resolver=self._eval_provider_snapshot,
            state_version_resolver=self._resolve_configuration_version,
            provider_binding_resolver=self._eval_provider_binding_sha256,
            budget_manager=self.budget_manager,
            budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
            audit_ledger=self.audit_ledger,
            security_event_ledger=self.security_event_ledger,
            identity_vault=self.identity_vault,
            adapter_factory=self._adapter_factory,
            eval_ledger=self.eval_ledger,
        )
        self.targeted_resume_eval = TargetedResumeLiveEvalService(
            credential_vault=self.credential_vault,
            consent_registry=self.consent_registry,
            snapshot_resolver=self._eval_provider_snapshot,
            state_version_resolver=self._resolve_configuration_version,
            provider_binding_resolver=self._eval_provider_binding_sha256,
            budget_manager=self.budget_manager,
            budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
            audit_ledger=self.audit_ledger,
            security_event_ledger=self.security_event_ledger,
            identity_vault=self.identity_vault,
            adapter_factory=self._adapter_factory,
            eval_ledger=self.eval_ledger,
        )
        self.reviewer_eval = ReviewerLiveEvalService(
            credential_vault=self.credential_vault,
            consent_registry=self.consent_registry,
            snapshot_resolver=self._eval_provider_snapshot,
            state_version_resolver=self._resolve_configuration_version,
            provider_binding_resolver=self._eval_provider_binding_sha256,
            budget_manager=self.budget_manager,
            budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
            audit_ledger=self.audit_ledger,
            security_event_ledger=self.security_event_ledger,
            identity_vault=self.identity_vault,
            adapter_factory=self._adapter_factory,
            eval_ledger=self.eval_ledger,
        )
        self.single_node_canary_execution = (
            SingleNodeCanaryExecutionService(
                credential_vault=self.credential_vault,
                consent_registry=self.consent_registry,
                budget_manager=self.budget_manager,
                budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
                audit_ledger=self.audit_ledger,
                security_event_ledger=self.security_event_ledger,
                identity_vault=self.identity_vault,
                adapter_factory=self._adapter_factory,
                snapshot_resolver=self._eval_provider_snapshot,
                state_version_resolver=(
                    self._resolve_configuration_version
                ),
                provider_binding_resolver=(
                    self._eval_provider_binding_sha256
                ),
                execution_preview_resolver=(
                    self.prepare_synthetic_six_step_execution_envelope
                ),
                eval_ledger=self.eval_ledger,
                artifact_store=self.canary_artifact_store,
            )
        )
        self.single_case_next_node_execution = (
            SingleCaseNextNodeExecutionService(
                credential_vault=self.credential_vault,
                consent_registry=self.consent_registry,
                budget_manager=self.budget_manager,
                budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
                audit_ledger=self.audit_ledger,
                security_event_ledger=self.security_event_ledger,
                identity_vault=self.identity_vault,
                adapter_factory=self._adapter_factory,
                snapshot_resolver=self._eval_provider_snapshot,
                state_version_resolver=self._resolve_configuration_version,
                provider_binding_resolver=self._eval_provider_binding_sha256,
                eval_ledger=self.eval_ledger,
            )
        )
        self.single_case_match_node_execution = (
            SingleCaseMatchNodeExecutionService(
                credential_vault=self.credential_vault,
                consent_registry=self.consent_registry,
                budget_manager=self.budget_manager,
                budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
                audit_ledger=self.audit_ledger,
                security_event_ledger=self.security_event_ledger,
                identity_vault=self.identity_vault,
                adapter_factory=self._adapter_factory,
                snapshot_resolver=self._eval_provider_snapshot,
                state_version_resolver=self._resolve_configuration_version,
                provider_binding_resolver=self._eval_provider_binding_sha256,
                eval_ledger=self.eval_ledger,
            )
        )
        self.single_case_score_node_execution = (
            SingleCaseScoreNodeExecutionService(
                eval_ledger=self.eval_ledger,
            )
        )
        self.single_case_questions_node_preflight = (
            SingleCaseQuestionsNodePreflightService(
                consent_registry=self.consent_registry,
                budget_manager=self.budget_manager,
                budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
                snapshot_resolver=self._eval_provider_snapshot,
                provider_binding_resolver=(
                    self._eval_provider_binding_sha256
                ),
            )
        )
        self.single_case_questions_node_execution = (
            SingleCaseQuestionsNodeExecutionService(
                preflight_service=self.single_case_questions_node_preflight,
                credential_vault=self.credential_vault,
                consent_registry=self.consent_registry,
                budget_manager=self.budget_manager,
                budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
                audit_ledger=self.audit_ledger,
                security_event_ledger=self.security_event_ledger,
                identity_vault=self.identity_vault,
                adapter_factory=self._adapter_factory,
                snapshot_resolver=self._eval_provider_snapshot,
                state_version_resolver=self._resolve_configuration_version,
                provider_binding_resolver=self._eval_provider_binding_sha256,
                eval_ledger=self.eval_ledger,
            )
        )
        self.single_case_first_answer_preflight = (
            SingleCaseFirstAnswerPreflightService(
                consent_registry=self.consent_registry,
                budget_manager=self.budget_manager,
                budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
                snapshot_resolver=self._eval_provider_snapshot,
                provider_binding_resolver=(
                    self._eval_provider_binding_sha256
                ),
            )
        )

    def status(self) -> BailianSetupStatus:
        with self._lock:
            workspace_id = self._workspace_id_or_none()
            api_key_configured = self.credential_vault.provider_api_key_configured(
                BAILIAN_PROVIDER_ID
            )
            profile = (
                BailianCertificationProfile(workspace_id=workspace_id)
                if workspace_id is not None
                else None
            )
            consent = self._active_consent(profile)
            last_extract_requirements_eval = (
                self.extract_requirements_eval.last_result()
            )
            last_resume_evidence_eval = (
                self.resume_evidence_eval.last_result()
            )
            last_match_requirements_eval = (
                self.match_requirements_eval.last_result()
            )
            last_clarification_questions_eval = (
                self.clarification_questions_eval.last_result()
            )
            last_user_evidence_eval = (
                self.user_evidence_eval.last_result()
            )
            last_optimization_plan_eval = (
                self.optimization_plan_eval.last_result()
            )
            last_targeted_resume_eval = (
                self.targeted_resume_eval.last_result()
            )
            last_reviewer_eval = self.reviewer_eval.last_result()
            model_snapshot = (
                profile.model_snapshot
                if profile
                else BailianCertificationProfile(
                    workspace_id="llm-not-configured"
                ).model_snapshot
            )
            eval_ledger_integrity_verified = (
                self.eval_ledger.verify_integrity()
            )
            current_provider_binding = self._eval_provider_binding_sha256()
            component_certification = build_component_certification_audit(
                current_model_snapshot=model_snapshot,
                provider_binding_sha256=current_provider_binding,
                eval_ledger_persistent=self.eval_ledger.persistent,
                eval_ledger_integrity_verified=(
                    eval_ledger_integrity_verified
                ),
                model_results={
                    "extract_job_requirements": (
                        last_extract_requirements_eval
                    ),
                    "extract_resume_evidence": last_resume_evidence_eval,
                    "match_requirements_to_evidence": (
                        last_match_requirements_eval
                    ),
                    "generate_clarification_questions": (
                        last_clarification_questions_eval
                    ),
                    "validate_user_evidence": last_user_evidence_eval,
                    "generate_resume_optimization_plan": (
                        last_optimization_plan_eval
                    ),
                    "generate_targeted_resume": last_targeted_resume_eval,
                    "review_resume_and_generate_defense_pack": (
                        last_reviewer_eval
                    ),
                },
            )
            last_single_node_canary_result = (
                self.single_node_canary_execution.last_result()
            )
            if (
                last_single_node_canary_result is None
                and current_provider_binding is not None
                and component_certification.component_gate == "pass"
            ):
                current_six_step_plan = (
                    build_synthetic_six_step_end_to_end_plan(
                        component_manifest_sha256=(
                            component_certification.manifest_sha256
                        ),
                        provider_binding_sha256=current_provider_binding,
                    )
                )
                last_single_node_canary_result = (
                    self.single_node_canary_execution.restore_last_result(
                        provider_binding_sha256=current_provider_binding,
                        plan_sha256=current_six_step_plan.manifest_sha256,
                    )
                )
            last_single_case_next_node_result = (
                self.single_case_next_node_execution.last_result()
            )
            if (
                last_single_case_next_node_result is None
                and current_provider_binding is not None
                and component_certification.component_gate == "pass"
            ):
                current_six_step_plan = (
                    build_synthetic_six_step_end_to_end_plan(
                        component_manifest_sha256=(
                            component_certification.manifest_sha256
                        ),
                        provider_binding_sha256=current_provider_binding,
                    )
                )
                last_single_case_next_node_result = (
                    self.single_case_next_node_execution.restore_last_result(
                        provider_binding_sha256=current_provider_binding,
                        plan_sha256=current_six_step_plan.manifest_sha256,
                    )
                )
            last_single_case_match_node_result = (
                self.single_case_match_node_execution.last_result()
            )
            if (
                last_single_case_match_node_result is None
                and current_provider_binding is not None
                and component_certification.component_gate == "pass"
            ):
                current_six_step_plan = (
                    build_synthetic_six_step_end_to_end_plan(
                        component_manifest_sha256=(
                            component_certification.manifest_sha256
                        ),
                        provider_binding_sha256=current_provider_binding,
                    )
                )
                last_single_case_match_node_result = (
                    self.single_case_match_node_execution.restore_last_result(
                        provider_binding_sha256=current_provider_binding,
                        plan_sha256=current_six_step_plan.manifest_sha256,
                    )
                )
            last_single_case_score_node_result = (
                self.single_case_score_node_execution.last_result()
            )
            if (
                last_single_case_score_node_result is None
                and current_provider_binding is not None
                and component_certification.component_gate == "pass"
            ):
                current_six_step_plan = (
                    build_synthetic_six_step_end_to_end_plan(
                        component_manifest_sha256=(
                            component_certification.manifest_sha256
                        ),
                        provider_binding_sha256=current_provider_binding,
                    )
                )
            last_single_case_questions_node_result = (
                self.single_case_questions_node_execution.last_result()
            )
            if (
                last_single_case_questions_node_result is None
                and current_provider_binding is not None
                and component_certification.component_gate == "pass"
            ):
                current_six_step_plan = build_synthetic_six_step_end_to_end_plan(
                    component_manifest_sha256=component_certification.manifest_sha256,
                    provider_binding_sha256=current_provider_binding,
                )
                last_single_case_questions_node_result = (
                    self.single_case_questions_node_execution.restore_last_result(
                        provider_binding_sha256=current_provider_binding,
                        plan_sha256=current_six_step_plan.manifest_sha256,
                    )
                )
                last_single_case_score_node_result = (
                    self.single_case_score_node_execution.restore_last_result(
                        provider_binding_sha256=current_provider_binding,
                        plan_sha256=current_six_step_plan.manifest_sha256,
                    )
                )
            eval_budget = self.budget_manager.snapshot(
                SMOKE_EVAL_BUDGET_ACCOUNT_ID
            )
            return BailianSetupStatus(
                workspace_id=workspace_id,
                endpoint=profile.endpoint if profile else None,
                model_snapshot=model_snapshot,
                adapter_version=(
                    profile.adapter_version
                    if profile
                    else BailianCertificationProfile(
                        workspace_id="llm-not-configured"
                    ).adapter_version
                ),
                certification_level=(
                    "nine-tool-component-eval-passed"
                    if component_certification.component_gate == "pass"
                    else (
                        "reviewer-defense-live-eval-passed"
                        if last_reviewer_eval
                        and last_reviewer_eval.eval_gate == "pass"
                        else (
                            "targeted-resume-live-eval-passed"
                            if last_targeted_resume_eval
                            and last_targeted_resume_eval.eval_gate == "pass"
                            else (
                                "optimization-plan-live-eval-passed"
                                if last_optimization_plan_eval
                                and last_optimization_plan_eval.eval_gate
                                == "pass"
                                else (
                                    "user-evidence-live-eval-passed"
                                    if last_user_evidence_eval
                                    and last_user_evidence_eval.eval_gate
                                    == "pass"
                                    else (
                                        "clarification-questions-live-eval-passed"
                                        if last_clarification_questions_eval
                                        and last_clarification_questions_eval.eval_gate
                                        == "pass"
                                        else (
                                            "match-requirements-live-eval-passed"
                                            if last_match_requirements_eval
                                            and last_match_requirements_eval.eval_gate
                                            == "pass"
                                            else (
                                                "resume-evidence-live-eval-passed"
                                                if last_resume_evidence_eval
                                                and last_resume_evidence_eval.eval_gate
                                                == "pass"
                                                else (
                                                    "extract-requirements-live-eval-passed"
                                                    if last_extract_requirements_eval
                                                    and last_extract_requirements_eval.eval_gate
                                                    == "pass"
                                                    else (
                                                        "synthetic-live-smoke-verified"
                                                        if self._last_smoke_result
                                                        and self._last_smoke_result.status
                                                        == "succeeded"
                                                        else (
                                                            "policy-reviewed-adapter-mock-only"
                                                        )
                                                    )
                                                )
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                ),
                api_key_configured=api_key_configured,
                configuration_complete=profile is not None and api_key_configured,
                consent_granted=consent is not None,
                consent_id=consent.consent_id if consent else None,
                consent_granted_at=consent.granted_at if consent else None,
                allowed_data_classes=[
                    PrivacyDataClass.JOB_SENSITIVE,
                    PrivacyDataClass.DERIVED_METADATA,
                ],
                retention_rule=RETENTION_RULE,
                privacy_policy_version=(
                    profile.privacy_policy_version
                    if profile
                    else BailianCertificationProfile(
                        workspace_id="llm-not-configured"
                    ).privacy_policy_version
                ),
                price_version=(
                    profile.price_version
                    if profile
                    else BailianCertificationProfile(
                        workspace_id="llm-not-configured"
                    ).price_version
                ),
                reviewed_at="2026-07-16",
                live_smoke_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                ),
                last_smoke_result=self._last_smoke_result,
                live_extract_requirements_eval_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                ),
                last_extract_requirements_eval=last_extract_requirements_eval,
                live_resume_evidence_eval_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                ),
                last_resume_evidence_eval=last_resume_evidence_eval,
                live_match_requirements_eval_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                ),
                last_match_requirements_eval=(
                    last_match_requirements_eval
                ),
                live_clarification_questions_eval_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                ),
                last_clarification_questions_eval=(
                    last_clarification_questions_eval
                ),
                user_evidence_eval_preview_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                ),
                last_user_evidence_eval=last_user_evidence_eval,
                optimization_plan_eval_preview_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                ),
                last_optimization_plan_eval=(
                    last_optimization_plan_eval
                ),
                targeted_resume_eval_preview_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                ),
                last_targeted_resume_eval=last_targeted_resume_eval,
                reviewer_eval_preview_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                ),
                last_reviewer_eval=last_reviewer_eval,
                component_certification=component_certification,
                six_step_eval_contract_preview_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                    and component_certification.component_gate == "pass"
                ),
                six_step_execution_envelope_preview_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                    and component_certification.component_gate == "pass"
                    and self.eval_ledger.persistent
                    and eval_ledger_integrity_verified
                ),
                six_step_recovery_drill_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                    and component_certification.component_gate == "pass"
                    and self.eval_ledger.persistent
                    and eval_ledger_integrity_verified
                ),
                six_step_single_case_executor_drill_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                    and component_certification.component_gate == "pass"
                    and self.eval_ledger.persistent
                    and eval_ledger_integrity_verified
                ),
                six_step_node_execution_control_drill_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                    and component_certification.component_gate == "pass"
                    and self.eval_ledger.persistent
                    and eval_ledger_integrity_verified
                ),
                six_step_node_transaction_drill_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                    and component_certification.component_gate == "pass"
                    and self.eval_ledger.persistent
                    and eval_ledger_integrity_verified
                ),
                six_step_single_node_canary_preview_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                    and component_certification.component_gate == "pass"
                    and self.eval_ledger.persistent
                    and eval_ledger_integrity_verified
                ),
                single_node_canary_execution_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                    and component_certification.component_gate == "pass"
                    and self.eval_ledger.persistent
                    and eval_ledger_integrity_verified
                    and last_single_node_canary_result is None
                ),
                last_single_node_canary_result=last_single_node_canary_result,
                single_case_six_step_preflight_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                    and component_certification.component_gate == "pass"
                    and self.eval_ledger.persistent
                    and eval_ledger_integrity_verified
                    and last_single_node_canary_result is not None
                    and last_single_node_canary_result.status == "completed"
                    and last_single_node_canary_result.eval_gate == "pass"
                ),
                single_case_execution_bootstrap_preview_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                    and component_certification.component_gate == "pass"
                    and self.eval_ledger.persistent
                    and eval_ledger_integrity_verified
                    and last_single_node_canary_result is not None
                    and last_single_node_canary_result.status == "completed"
                    and last_single_node_canary_result.eval_gate == "pass"
                    and last_single_node_canary_result.provider_result_durably_staged
                    and last_single_node_canary_result.encrypted_result_artifact_id
                    is not None
                ),
                last_single_case_next_node_result=(
                    last_single_case_next_node_result
                ),
                single_case_match_node_execution_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                    and component_certification.component_gate == "pass"
                    and self.eval_ledger.persistent
                    and eval_ledger_integrity_verified
                    and last_single_case_next_node_result is not None
                    and last_single_case_next_node_result.status == "completed"
                    and last_single_case_next_node_result.eval_gate == "pass"
                    and last_single_case_next_node_result.formal_eval_checkpoint_committed
                    and last_single_case_match_node_result is None
                ),
                last_single_case_match_node_result=(
                    last_single_case_match_node_result
                ),
                single_case_score_node_execution_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                    and component_certification.component_gate == "pass"
                    and self.eval_ledger.persistent
                    and eval_ledger_integrity_verified
                    and last_single_case_match_node_result is not None
                    and last_single_case_match_node_result.status == "completed"
                    and last_single_case_match_node_result.eval_gate == "pass"
                    and last_single_case_match_node_result.formal_eval_checkpoint_committed
                    and last_single_case_score_node_result is None
                ),
                last_single_case_score_node_result=(
                    last_single_case_score_node_result
                ),
                single_case_questions_node_preflight_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                    and component_certification.component_gate == "pass"
                    and self.eval_ledger.persistent
                    and eval_ledger_integrity_verified
                    and last_single_case_match_node_result is not None
                    and last_single_case_match_node_result.status == "completed"
                    and last_single_case_match_node_result.eval_gate == "pass"
                    and last_single_case_match_node_result.formal_eval_checkpoint_committed
                    and last_single_case_score_node_result is not None
                    and last_single_case_score_node_result.status == "completed"
                    and last_single_case_score_node_result.deterministic_gate == "pass"
                    and last_single_case_score_node_result.formal_checkpoint_committed
                    and last_single_case_questions_node_result is None
                ),
                single_case_questions_node_execution_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                    and component_certification.component_gate == "pass"
                    and self.eval_ledger.persistent
                    and eval_ledger_integrity_verified
                    and last_single_case_score_node_result is not None
                    and last_single_case_score_node_result.status == "completed"
                    and last_single_case_score_node_result.deterministic_gate == "pass"
                    and last_single_case_score_node_result.formal_checkpoint_committed
                    and last_single_case_match_node_result is not None
                    and last_single_case_questions_node_result is None
                ),
                last_single_case_questions_node_result=(
                    last_single_case_questions_node_result
                ),
                single_case_first_answer_preflight_available=(
                    profile is not None
                    and api_key_configured
                    and consent is not None
                    and component_certification.component_gate == "pass"
                    and self.eval_ledger.persistent
                    and eval_ledger_integrity_verified
                    and last_single_case_questions_node_result is not None
                    and last_single_case_questions_node_result.status
                    == "completed"
                    and last_single_case_questions_node_result.eval_gate
                    == "pass"
                    and last_single_case_questions_node_result
                    .formal_eval_checkpoint_committed
                    and last_single_case_score_node_result is not None
                    and last_single_case_match_node_result is not None
                ),
                eval_ledger_persistent=self.eval_ledger.persistent,
                eval_ledger_integrity_verified=(
                    eval_ledger_integrity_verified
                ),
                eval_budget_spent_yuan=eval_budget.spent_yuan,
                eval_budget_remaining_yuan=max(
                    0.0,
                    eval_budget.hard_limit_yuan
                    - eval_budget.spent_yuan
                    - eval_budget.reserved_yuan,
                ),
                official_sources=[
                    ProviderPolicySource(
                        title="百炼隐私说明",
                        url="https://help.aliyun.com/zh/model-studio/privacy-notice",
                    ),
                    ProviderPolicySource(
                        title="百炼服务协议",
                        url="https://terms.alicdn.com/legal-agreement/terms/common_platform_service/20230728213935489/20230728213935489.html",
                    ),
                    ProviderPolicySource(
                        title="OpenAI 兼容接口",
                        url="https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope",
                    ),
                    ProviderPolicySource(
                        title="模型价格",
                        url="https://help.aliyun.com/zh/model-studio/model-pricing",
                    ),
                ],
            )

    def configure(self, request: ConfigureBailianRequest) -> BailianSetupStatus:
        try:
            profile = BailianCertificationProfile(workspace_id=request.workspace_id)
        except ValueError as exc:
            raise AgentServiceError(
                "bailian_workspace_invalid",
                "Workspace ID 格式无效；请只粘贴业务空间 ID，不要粘贴 API Host 或完整网址。",
                422,
            ) from exc
        try:
            api_key = validate_bailian_workspace_api_key(request.api_key)
        except ValueError as exc:
            raise AgentServiceError(
                "bailian_api_key_invalid",
                "API Key 不是当前百炼新版按量付费 Workspace Key；应以 sk-ws 开头。",
                422,
            ) from exc
        with self._lock:
            self._revoke_active_consent()
            self._invalidate_smoke_state()
            self.credential_vault.put_provider_workspace_id(
                BAILIAN_PROVIDER_ID,
                profile.workspace_id,
            )
            try:
                self.credential_vault.put_provider_api_key(BAILIAN_PROVIDER_ID, api_key)
            except Exception:
                self.credential_vault.delete_provider_workspace_id(BAILIAN_PROVIDER_ID)
                raise
            self._configuration_version += 1
            self.extract_requirements_eval.invalidate()
            self.resume_evidence_eval.invalidate()
            self.match_requirements_eval.invalidate()
            self.clarification_questions_eval.invalidate()
            self.user_evidence_eval.invalidate()
            self.optimization_plan_eval.invalidate()
            self.targeted_resume_eval.invalidate()
            self.reviewer_eval.invalidate()
            return self.status()

    def grant_consent(self, request: GrantBailianConsentRequest) -> BailianSetupStatus:
        with self._lock:
            workspace_id = self._workspace_id_or_none()
            if workspace_id is None or not self.credential_vault.provider_api_key_configured(
                BAILIAN_PROVIDER_ID
            ):
                raise AgentServiceError(
                    "bailian_configuration_incomplete",
                    "必须先完整保存 Workspace ID 和 API Key，才能授予云端合成 Eval 权限。",
                    409,
                )
            profile = BailianCertificationProfile(workspace_id=workspace_id)
            if (
                request.endpoint != profile.endpoint
                or request.privacy_policy_version != profile.privacy_policy_version
            ):
                raise AgentServiceError(
                    "bailian_consent_snapshot_stale",
                    "页面中的端点或隐私政策版本已经变化，请刷新后重新确认。",
                    409,
                )
            self._revoke_active_consent()
            self._invalidate_smoke_state()
            consent = ProviderConsentRecord(
                consent_id=f"bailian-synthetic-eval-{uuid.uuid4()}",
                provider_id=profile.provider_id,
                endpoint=profile.endpoint,
                purposes=[request.purpose],
                allowed_data_classes=[
                    PrivacyDataClass.JOB_SENSITIVE,
                    PrivacyDataClass.DERIVED_METADATA,
                ],
                retention_rule=RETENTION_RULE,
                privacy_policy_version=profile.privacy_policy_version,
                granted_at=datetime.now(timezone.utc),
            )
            self.consent_registry.grant(consent)
            self._active_consent_id = consent.consent_id
            self._configuration_version += 1
            return self.status()

    def revoke_consent(self, _request: RevokeBailianConsentRequest) -> BailianSetupStatus:
        with self._lock:
            self._revoke_active_consent()
            self._invalidate_smoke_state()
            self._configuration_version += 1
            return self.status()

    def delete_configuration(
        self,
        _request: DeleteBailianConfigurationRequest,
    ) -> BailianSetupStatus:
        with self._lock:
            self._revoke_active_consent()
            self._invalidate_smoke_state()
            self.credential_vault.delete_provider_api_key(BAILIAN_PROVIDER_ID)
            self.credential_vault.delete_provider_workspace_id(BAILIAN_PROVIDER_ID)
            self._configuration_version += 1
            self.extract_requirements_eval.invalidate()
            self.resume_evidence_eval.invalidate()
            self.match_requirements_eval.invalidate()
            self.clarification_questions_eval.invalidate()
            self.user_evidence_eval.invalidate()
            self.optimization_plan_eval.invalidate()
            self.targeted_resume_eval.invalidate()
            self.reviewer_eval.invalidate()
            return self.status()

    def prepare_smoke(self) -> BailianSmokePreview:
        """Creates a short-lived preview. This method performs no provider call."""
        with self._lock:
            workspace_id = self._workspace_id_or_none()
            if workspace_id is None or not self.credential_vault.provider_api_key_configured(
                BAILIAN_PROVIDER_ID
            ):
                raise AgentServiceError(
                    "bailian_configuration_incomplete",
                    "必须先完成百炼 Workspace ID 和 API Key 配置。",
                    409,
                )
            profile = BailianCertificationProfile(workspace_id=workspace_id)
            consent = self._active_consent(profile)
            if consent is None:
                raise AgentServiceError(
                    "bailian_consent_required",
                    "必须先授予当前快照的合成 Eval 权限。",
                    409,
                )
            self._remove_expired_previews()
            prepared = _PreparedBailianSmoke(
                preview_token=uuid.uuid4().hex + uuid.uuid4().hex,
                expires_at=datetime.now(timezone.utc) + SMOKE_PREVIEW_TTL,
                configuration_version=self._configuration_version,
                workspace_id=workspace_id,
                endpoint=profile.endpoint,
                model_snapshot=profile.model_snapshot,
                consent_id=consent.consent_id,
                privacy_policy_version=profile.privacy_policy_version,
                price_version=profile.price_version,
            )
            self._prepared_smokes[prepared.preview_token] = prepared
            return self._preview_response(prepared)

    def run_smoke(self, request: RunBailianSmokeRequest) -> BailianSmokeResult:
        prepared = self._consume_prepared_smoke(request)
        profile = BailianCertificationProfile(workspace_id=prepared.workspace_id)
        attempt_id = f"bailian-smoke-{uuid.uuid4()}"
        gateway_request = GatewayCallRequest(
            call_id=attempt_id,
            session_id=SMOKE_SESSION_ID,
            tool="model_eval_runner",
            stage=BusinessStage.MATERIALS,
            input_state_version=prepared.configuration_version,
            provider_id=profile.provider_id,
            endpoint=profile.endpoint,
            model_snapshot=profile.model_snapshot,
            purpose="model_eval_runner",
            fields=[
                OutboundField(
                    name="synthetic_eval_case",
                    value=json.dumps(
                        {
                            "case_id": SMOKE_SYNTHETIC_CASE_ID,
                            "job": "虚构岗位：维护 Python 数据服务并编写单元测试。",
                            "resume": "虚构候选人：完成课程数据服务并核对测试结果。",
                            "task": "仅验证固定 JSON 连通性标记，不评价简历。",
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    ),
                    data_class=PrivacyDataClass.JOB_SENSITIVE,
                    source_refs=[f"built-in:{SMOKE_SYNTHETIC_CASE_ID}"],
                    media_type="application/json",
                )
            ],
            output_contract=(
                'Return exactly {"status":"ok","marker":"M4_2B_SYNTHETIC_OK"}; '
                "use these two keys and values only."
            ),
            max_output_tokens=SMOKE_MAX_OUTPUT_TOKENS,
            consent_id=prepared.consent_id,
            execution_kind=ModelExecutionKind.MODEL_EVAL,
            budget_account_ids=[SMOKE_EVAL_BUDGET_ACCOUNT_ID],
            synthetic_material=True,
        )
        adapter: BailianProviderAdapter | None = None
        try:
            adapter = self._adapter_factory(profile, self.credential_vault)
            gateway = OutboundPrivacyGateway(
                policy=profile.gateway_policy(),
                provider_adapter=adapter,
                consent_registry=self.consent_registry,
                budget_manager=self.budget_manager,
                audit_ledger=self.audit_ledger,
                security_event_ledger=self.security_event_ledger,
                identity_vault=self.identity_vault,
                state_version_resolver=self._resolve_configuration_version,
            )
            response = gateway.invoke(gateway_request)
            self._validate_smoke_output(response.output_text)
            if response.actual_cost_yuan > SMOKE_COST_CEILING_YUAN + 1e-9:
                raise AgentServiceError(
                    "bailian_smoke_cost_ceiling_exceeded",
                    "本次返回用量超过冒烟调用的前台费用上限，结果已拒绝。",
                    502,
                )
            with self._lock:
                if self._configuration_version != prepared.configuration_version:
                    raise AgentServiceError(
                        "bailian_smoke_state_changed",
                        "调用期间 Provider 配置或授权发生变化，旧结果已拒绝。",
                        409,
                    )
                result = BailianSmokeResult(
                    attempt_id=attempt_id,
                    status="succeeded",
                    completed_at=datetime.now(timezone.utc),
                    endpoint=prepared.endpoint,
                    model_snapshot=response.model_snapshot,
                    provider_request_id=response.provider_request_id,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    actual_cost_yuan=response.actual_cost_yuan,
                    output_marker=SMOKE_OUTPUT_MARKER,
                )
                self._last_smoke_result = result
                return result.model_copy(deep=True)
        except AgentServiceError as exc:
            self._record_smoke_failure(prepared, attempt_id, exc.code)
            raise
        except Exception as exc:
            self._record_smoke_failure(
                prepared,
                attempt_id,
                "bailian_smoke_internal_error",
            )
            raise AgentServiceError(
                "bailian_smoke_internal_error",
                "合成冒烟调用没有安全完成。",
                500,
            ) from exc
        finally:
            if adapter is not None:
                try:
                    adapter.close()
                except Exception:
                    pass

    def prepare_extract_requirements_eval(
        self,
    ) -> ExtractRequirementsEvalWavePreview:
        return self.extract_requirements_eval.prepare()

    def run_extract_requirements_eval(
        self,
        request: RunExtractRequirementsEvalWaveRequest,
    ) -> ExtractRequirementsEvalWaveResult:
        return self.extract_requirements_eval.run(request)

    def prepare_resume_evidence_eval(
        self,
    ) -> ResumeEvidenceEvalWavePreview:
        return self.resume_evidence_eval.prepare()

    def run_resume_evidence_eval(
        self,
        request: RunResumeEvidenceEvalWaveRequest,
    ) -> ResumeEvidenceEvalWaveResult:
        return self.resume_evidence_eval.run(request)

    def prepare_match_requirements_eval(
        self,
    ) -> MatchRequirementsEvalWavePreview:
        return self.match_requirements_eval.prepare()

    def run_match_requirements_eval(
        self,
        request: RunMatchRequirementsEvalWaveRequest,
    ) -> MatchRequirementsEvalWaveResult:
        return self.match_requirements_eval.run(request)

    def prepare_clarification_questions_eval(
        self,
    ) -> ClarificationQuestionsEvalWavePreview:
        return self.clarification_questions_eval.prepare()

    def run_clarification_questions_eval(
        self,
        request: RunClarificationQuestionsEvalWaveRequest,
    ) -> ClarificationQuestionsEvalWaveResult:
        return self.clarification_questions_eval.run(request)

    def prepare_user_evidence_eval(
        self,
    ) -> UserEvidenceEvalWavePreview:
        return self.user_evidence_eval.prepare()

    def run_user_evidence_eval(
        self,
        request: RunUserEvidenceEvalWaveRequest,
    ) -> UserEvidenceEvalWaveResult:
        return self.user_evidence_eval.run(request)

    def prepare_optimization_plan_eval(
        self,
    ) -> OptimizationPlanEvalPreview:
        return self.optimization_plan_eval.prepare()

    def run_optimization_plan_eval(
        self,
        request: RunOptimizationPlanEvalWaveRequest,
    ) -> OptimizationPlanEvalWaveResult:
        return self.optimization_plan_eval.run(request)

    def prepare_targeted_resume_eval(
        self,
    ) -> TargetedResumeEvalPreview:
        return self.targeted_resume_eval.prepare()

    def run_targeted_resume_eval(
        self,
        request: RunTargetedResumeEvalWaveRequest,
    ) -> TargetedResumeEvalWaveResult:
        return self.targeted_resume_eval.run(request)

    def prepare_reviewer_eval(self) -> ReviewerEvalPreview:
        return self.reviewer_eval.prepare()

    def run_reviewer_eval(
        self,
        request: RunReviewerEvalWaveRequest,
    ) -> ReviewerEvalWaveResult:
        return self.reviewer_eval.run(request)

    def prepare_synthetic_six_step_eval_contract(
        self,
    ) -> SyntheticSixStepEvalContractPreview:
        status = self.status()
        snapshot = self._eval_provider_snapshot()
        budget = self.budget_manager.snapshot(
            SMOKE_EVAL_BUDGET_ACCOUNT_ID
        )
        return build_synthetic_six_step_eval_contract_preview(
            component_certification=status.component_certification,
            provider_snapshot=snapshot,
            provider_binding_sha256=(
                self._eval_provider_binding_sha256()
            ),
            eval_budget_spent_yuan=budget.spent_yuan,
            eval_budget_remaining_yuan=max(
                0.0,
                budget.hard_limit_yuan
                - budget.spent_yuan
                - budget.reserved_yuan,
            ),
        )

    def prepare_synthetic_six_step_execution_envelope(
        self,
    ) -> SyntheticSixStepExecutionEnvelopePreview:
        status = self.status()
        snapshot = self._eval_provider_snapshot()
        budget = self.budget_manager.snapshot(
            SMOKE_EVAL_BUDGET_ACCOUNT_ID
        )
        return build_synthetic_six_step_execution_envelope_preview(
            component_certification=status.component_certification,
            provider_snapshot=snapshot,
            provider_binding_sha256=(
                self._eval_provider_binding_sha256()
            ),
            budget=budget,
            eval_ledger_persistent=status.eval_ledger_persistent,
            eval_ledger_integrity_verified=(
                status.eval_ledger_integrity_verified
            ),
        )

    def run_synthetic_six_step_recovery_drill(
        self,
    ) -> SyntheticSixStepRecoveryDrillResult:
        execution_preview = (
            self.prepare_synthetic_six_step_execution_envelope()
        )
        return execute_synthetic_six_step_recovery_drill(
            execution_preview
        )

    def run_synthetic_single_case_executor_drill(
        self,
    ) -> SyntheticSingleCaseExecutorDrillResult:
        execution_preview = (
            self.prepare_synthetic_six_step_execution_envelope()
        )
        return execute_single_case_executor_drill(execution_preview)

    def run_synthetic_node_execution_control_drill(
        self,
    ) -> SyntheticNodeExecutionControlDrillResult:
        execution_preview = (
            self.prepare_synthetic_six_step_execution_envelope()
        )
        return execute_node_execution_control_drill(execution_preview)

    def run_synthetic_node_transaction_drill(
        self,
    ) -> SyntheticNodeTransactionDrillResult:
        execution_preview = (
            self.prepare_synthetic_six_step_execution_envelope()
        )
        return execute_node_transaction_drill(execution_preview)

    def prepare_single_node_canary_preview(
        self,
    ) -> SingleNodeCanaryPreview:
        with self._lock:
            execution_preview = (
                self.prepare_synthetic_six_step_execution_envelope()
            )
            snapshot = self._eval_provider_snapshot()
            consent = self.consent_registry.get(snapshot.consent_id)
            budget = self.budget_manager.snapshot(
                SMOKE_EVAL_BUDGET_ACCOUNT_ID
            )
            self._remove_expired_previews()
            preview = build_single_node_canary_preview(
                execution_preview=execution_preview,
                provider_snapshot=snapshot,
                consent=consent,
                budget=budget,
            )
            self._prepared_single_node_canaries[
                preview.confirmation_token
            ] = preview.model_copy(deep=True)
            return preview

    def prepare_single_node_canary_execution(
        self,
    ) -> SingleNodeCanaryExecutionPreview:
        if self.status().component_certification.component_gate != "pass":
            raise AgentServiceError(
                "nine_tool_component_certification_incomplete",
                "九工具组件认证尚未全部通过，不能生成真实金丝雀执行确认。",
                409,
            )
        return self.single_node_canary_execution.prepare()

    def run_single_node_canary(
        self,
        request: RunSingleNodeCanaryRequest,
    ) -> SingleNodeCanaryRunResult:
        return self.single_node_canary_execution.run(request)

    def prepare_single_case_six_step_preflight(
        self,
    ) -> SingleCaseSixStepLivePreflight:
        status = self.status()
        execution_preview = (
            self.prepare_synthetic_six_step_execution_envelope()
        )
        snapshot = self._eval_provider_snapshot()
        consent = self.consent_registry.get(snapshot.consent_id)
        budget = self.budget_manager.snapshot(
            SMOKE_EVAL_BUDGET_ACCOUNT_ID
        )
        return build_single_case_six_step_live_preflight(
            execution_preview=execution_preview,
            provider_snapshot=snapshot,
            consent=consent,
            budget=budget,
            single_node_canary_result=(
                status.last_single_node_canary_result
            ),
        )

    def prepare_single_case_execution_bootstrap_preview(
        self,
    ) -> SingleCaseExecutionBootstrapPreview:
        status = self.status()
        execution_preview = self.prepare_synthetic_six_step_execution_envelope()
        preflight = self.prepare_single_case_six_step_preflight()
        return build_single_case_execution_bootstrap_preview(
            execution_preview=execution_preview,
            preflight=preflight,
            single_node_canary_result=status.last_single_node_canary_result,
            artifact_store=self.canary_artifact_store,
        )

    def commit_single_case_checkpoint_handoff(
        self,
        request: CommitSingleCaseCheckpointHandoffRequest,
    ) -> SingleCaseCheckpointHandoffResult:
        with self._lock:
            status = self.status()
            execution_preview = (
                self.prepare_synthetic_six_step_execution_envelope()
            )
            bootstrap = self.prepare_single_case_execution_bootstrap_preview()
            service = self._single_case_handoff_runtime(execution_preview)
            return service.commit(
                request=request,
                bootstrap=bootstrap,
                source_result=status.last_single_node_canary_result,
            )

    def prepare_single_case_next_node_execution(
        self,
    ) -> SingleCaseNextNodeExecutionPreview:
        with self._lock:
            status = self.status()
            source_result = status.last_single_node_canary_result
            if (
                source_result is None
                or source_result.status != "completed"
                or source_result.eval_gate != "pass"
            ):
                raise AgentServiceError(
                    "single_case_next_node_source_canary_missing",
                    "第 2 节点执行需要已通过的单节点真实金丝雀结果。",
                    409,
                )
            execution_preview = (
                self.prepare_synthetic_six_step_execution_envelope()
            )
            bootstrap = self.prepare_single_case_execution_bootstrap_preview()
            runtime = self._single_case_handoff_runtime(execution_preview)
            return self.single_case_next_node_execution.prepare(
                source_result=source_result,
                bootstrap=bootstrap,
                runtime=runtime,
            )

    def run_single_case_next_node(
        self,
        request: RunSingleCaseNextNodeRequest,
    ) -> SingleCaseNextNodeRunResult:
        return self.single_case_next_node_execution.run(request)

    def prepare_single_case_match_node_execution(
        self,
    ) -> SingleCaseMatchNodeExecutionPreview:
        with self._lock:
            status = self.status()
            source_result = status.last_single_case_next_node_result
            if (
                source_result is None
                or source_result.status != "completed"
                or source_result.eval_gate != "pass"
                or not source_result.formal_eval_checkpoint_committed
            ):
                raise AgentServiceError(
                    "single_case_match_node_source_missing",
                    "第 3 节点执行需要已通过并提交检查点的第 2 节点结果。",
                    409,
                )
            execution_preview = (
                self.prepare_synthetic_six_step_execution_envelope()
            )
            runtime = self._single_case_handoff_runtime(execution_preview)
            return self.single_case_match_node_execution.prepare(
                source_result=source_result,
                runtime=runtime,
            )

    def run_single_case_match_node(
        self,
        request: RunSingleCaseMatchNodeRequest,
    ) -> SingleCaseMatchNodeRunResult:
        return self.single_case_match_node_execution.run(request)

    def prepare_single_case_score_node_execution(
        self,
    ) -> SingleCaseScoreNodeExecutionPreview:
        with self._lock:
            status = self.status()
            source_result = status.last_single_case_match_node_result
            if (
                source_result is None
                or source_result.status != "completed"
                or source_result.eval_gate != "pass"
                or not source_result.formal_eval_checkpoint_committed
            ):
                raise AgentServiceError(
                    "single_case_score_node_source_missing",
                    "第 4 节点需要已通过并提交检查点的第 3 节点结果。",
                    409,
                )
            execution_preview = (
                self.prepare_synthetic_six_step_execution_envelope()
            )
            runtime = self._single_case_handoff_runtime(execution_preview)
            return self.single_case_score_node_execution.prepare(
                source_result=source_result,
                runtime=runtime,
            )

    def run_single_case_score_node(
        self,
        request: RunSingleCaseScoreNodeRequest,
    ) -> SingleCaseScoreNodeRunResult:
        return self.single_case_score_node_execution.run(request)

    def prepare_single_case_questions_node_preflight(
        self,
    ) -> SingleCaseQuestionsNodePreflight:
        with self._lock:
            status = self.status()
            source_result = status.last_single_case_score_node_result
            match_source_result = status.last_single_case_match_node_result
            if (
                source_result is None
                or source_result.status != "completed"
                or source_result.deterministic_gate != "pass"
                or not source_result.formal_checkpoint_committed
                or match_source_result is None
                or match_source_result.status != "completed"
                or match_source_result.eval_gate != "pass"
                or not match_source_result.formal_eval_checkpoint_committed
            ):
                raise AgentServiceError(
                    "single_case_questions_node_source_missing",
                    "第 5 节点预检需要已提交的第 3、4 节点终态来源链。",
                    409,
                )
            execution_preview = (
                self.prepare_synthetic_six_step_execution_envelope()
            )
            runtime = self._single_case_handoff_runtime(execution_preview)
            return self.single_case_questions_node_preflight.prepare(
                source_result=source_result,
                match_source_result=match_source_result,
                runtime=runtime,
            )

    def prepare_single_case_questions_node_execution(
        self,
    ) -> SingleCaseQuestionsNodeExecutionPreview:
        with self._lock:
            status = self.status()
            source_result = status.last_single_case_score_node_result
            match_source_result = status.last_single_case_match_node_result
            if (
                source_result is None
                or source_result.status != "completed"
                or source_result.deterministic_gate != "pass"
                or not source_result.formal_checkpoint_committed
                or match_source_result is None
                or match_source_result.status != "completed"
                or match_source_result.eval_gate != "pass"
                or not match_source_result.formal_eval_checkpoint_committed
            ):
                raise AgentServiceError(
                    "single_case_questions_node_source_missing",
                    "第 5 节点执行需要已提交的第 3、4 节点终态来源链。",
                    409,
                )
            execution_preview = self.prepare_synthetic_six_step_execution_envelope()
            runtime = self._single_case_handoff_runtime(execution_preview)
            return self.single_case_questions_node_execution.prepare(
                source_result=source_result,
                match_source_result=match_source_result,
                runtime=runtime,
            )

    def run_single_case_questions_node(
        self,
        request: RunSingleCaseQuestionsNodeRequest,
    ) -> SingleCaseQuestionsNodeRunResult:
        return self.single_case_questions_node_execution.run(request)

    def prepare_single_case_first_answer_preflight(
        self,
    ) -> SingleCaseFirstAnswerPreflight:
        with self._lock:
            status = self.status()
            source_result = status.last_single_case_questions_node_result
            score_source_result = status.last_single_case_score_node_result
            match_source_result = status.last_single_case_match_node_result
            if (
                source_result is None
                or source_result.status != "completed"
                or source_result.eval_gate != "pass"
                or not source_result.formal_eval_checkpoint_committed
                or score_source_result is None
                or match_source_result is None
            ):
                raise AgentServiceError(
                    "single_case_first_answer_source_missing",
                    "第 1 个回答停靠点需要第 3 至第 5 节点完整终态来源链。",
                    409,
                )
            execution_preview = (
                self.prepare_synthetic_six_step_execution_envelope()
            )
            runtime = self._single_case_handoff_runtime(execution_preview)
            return self.single_case_first_answer_preflight.prepare(
                source_result=source_result,
                score_source_result=score_source_result,
                match_source_result=match_source_result,
                runtime=runtime,
            )

    def _single_case_handoff_runtime(
        self,
        execution_preview: SyntheticSixStepExecutionEnvelopePreview,
    ) -> SingleCaseCheckpointHandoffService:
        service = self._single_case_checkpoint_handoff
        if (
            service is None
            or service.execution_preview.envelope.manifest_sha256
            != execution_preview.envelope.manifest_sha256
            or service.execution_preview.consent_id
            != execution_preview.consent_id
        ):
            service = SingleCaseCheckpointHandoffService(
                execution_preview=execution_preview,
                artifact_store=self.canary_artifact_store,
                ledger=self.eval_ledger,
            )
            self._single_case_checkpoint_handoff = service
        return service

    @property
    def active_consent_id(self) -> str | None:
        with self._lock:
            return self._active_consent_id

    def _workspace_id_or_none(self) -> str | None:
        try:
            return self.credential_vault.get_provider_workspace_id(BAILIAN_PROVIDER_ID)
        except PersistenceError as exc:
            if exc.code == "provider_workspace_missing":
                return None
            raise

    def _eval_provider_binding_sha256(self) -> str | None:
        workspace_id = self._workspace_id_or_none()
        if workspace_id is None:
            return None
        profile = BailianCertificationProfile(workspace_id=workspace_id)
        return provider_binding_sha256(
            provider_id=profile.provider_id,
            endpoint=profile.endpoint,
            model_snapshot=profile.model_snapshot,
            adapter_version=profile.adapter_version,
            privacy_policy_version=profile.privacy_policy_version,
            price_version=profile.price_version,
        )

    def _active_consent(
        self,
        profile: BailianCertificationProfile | None,
    ) -> ProviderConsentRecord | None:
        if self._active_consent_id is None or profile is None:
            return None
        consent = self.consent_registry.get(self._active_consent_id)
        if (
            consent is None
            or consent.revoked_at is not None
            or consent.provider_id != profile.provider_id
            or consent.endpoint != profile.endpoint
            or consent.privacy_policy_version != profile.privacy_policy_version
        ):
            return None
        return consent

    def _revoke_active_consent(self) -> None:
        if self._active_consent_id is not None:
            self.consent_registry.revoke(self._active_consent_id)
            self._active_consent_id = None

    def _invalidate_smoke_state(self) -> None:
        self._prepared_smokes.clear()
        self._prepared_single_node_canaries.clear()
        self._last_smoke_result = None
        self.single_node_canary_execution.invalidate()
        self.single_case_next_node_execution.invalidate()
        self.single_case_match_node_execution.invalidate()
        self.single_case_score_node_execution.invalidate()
        self.single_case_questions_node_execution.invalidate()
        self._single_case_checkpoint_handoff = None
        self.extract_requirements_eval.invalidate()
        self.resume_evidence_eval.invalidate()
        self.match_requirements_eval.invalidate()
        self.clarification_questions_eval.invalidate()
        self.user_evidence_eval.invalidate()
        self.optimization_plan_eval.invalidate()
        self.targeted_resume_eval.invalidate()
        self.reviewer_eval.invalidate()

    def _remove_expired_previews(self) -> None:
        now = datetime.now(timezone.utc)
        self._prepared_smokes = {
            token: preview
            for token, preview in self._prepared_smokes.items()
            if preview.expires_at > now
        }
        self._prepared_single_node_canaries = {
            token: preview
            for token, preview in self._prepared_single_node_canaries.items()
            if preview.expires_at > now
        }

    def _preview_response(self, prepared: _PreparedBailianSmoke) -> BailianSmokePreview:
        return BailianSmokePreview(
            preview_token=prepared.preview_token,
            expires_at=prepared.expires_at,
            endpoint=prepared.endpoint,
            model_snapshot=prepared.model_snapshot,
            consent_id=prepared.consent_id,
            data_categories=[
                PrivacyDataClass.JOB_SENSITIVE,
                PrivacyDataClass.DERIVED_METADATA,
            ],
            privacy_policy_version=prepared.privacy_policy_version,
            price_version=prepared.price_version,
        )

    def _consume_prepared_smoke(
        self,
        request: RunBailianSmokeRequest,
    ) -> _PreparedBailianSmoke:
        with self._lock:
            prepared = self._prepared_smokes.pop(request.preview_token, None)
            if prepared is None:
                raise AgentServiceError(
                    "bailian_smoke_preview_invalid",
                    "联网预检不存在或已经使用；请重新生成预检。",
                    409,
                )
            if prepared.expires_at <= datetime.now(timezone.utc):
                raise AgentServiceError(
                    "bailian_smoke_preview_expired",
                    "联网预检已过期；请重新生成并确认。",
                    409,
                )
            if (
                request.endpoint != prepared.endpoint
                or request.model_snapshot != prepared.model_snapshot
                or request.consent_id != prepared.consent_id
                or request.privacy_policy_version != prepared.privacy_policy_version
                or request.price_version != prepared.price_version
            ):
                raise AgentServiceError(
                    "bailian_smoke_preview_binding_changed",
                    "最终确认与预检快照不一致；旧预检已作废。",
                    409,
                )
            profile = BailianCertificationProfile(workspace_id=prepared.workspace_id)
            consent = self._active_consent(profile)
            if (
                prepared.configuration_version != self._configuration_version
                or consent is None
                or consent.consent_id != prepared.consent_id
            ):
                raise AgentServiceError(
                    "bailian_smoke_preview_stale",
                    "Provider 配置或授权已经变化；旧预检已作废。",
                    409,
                )
            return prepared

    def _resolve_configuration_version(self, _session_id: str) -> int:
        with self._lock:
            return self._configuration_version

    def _eval_provider_snapshot(self) -> EvalProviderSnapshot:
        with self._lock:
            workspace_id = self._workspace_id_or_none()
            if (
                workspace_id is None
                or not self.credential_vault.provider_api_key_configured(
                    BAILIAN_PROVIDER_ID
                )
            ):
                raise AgentServiceError(
                    "bailian_configuration_incomplete",
                    "必须先完成百炼 Workspace ID 和 API Key 配置。",
                    409,
                )
            profile = BailianCertificationProfile(workspace_id=workspace_id)
            consent = self._active_consent(profile)
            if consent is None:
                raise AgentServiceError(
                    "bailian_consent_required",
                    "必须先授予当前快照的合成 Eval 权限。",
                    409,
                )
            return EvalProviderSnapshot(
                profile=profile,
                consent_id=consent.consent_id,
                configuration_version=self._configuration_version,
            )

    def _validate_smoke_output(self, output_text: str) -> None:
        try:
            payload = json.loads(output_text)
        except (json.JSONDecodeError, TypeError) as exc:
            raise AgentServiceError(
                "bailian_smoke_output_contract_invalid",
                "百炼返回内容不符合合成冒烟的固定 JSON 合同。",
                502,
            ) from exc
        if payload != {"status": "ok", "marker": SMOKE_OUTPUT_MARKER}:
            raise AgentServiceError(
                "bailian_smoke_output_contract_invalid",
                "百炼返回内容不符合合成冒烟的固定 JSON 合同。",
                502,
            )

    def _record_smoke_failure(
        self,
        prepared: _PreparedBailianSmoke,
        attempt_id: str,
        failure_code: str,
    ) -> None:
        with self._lock:
            # A concurrent reconfiguration/revocation owns the new visible state. Do not
            # reintroduce a result that belongs to the invalidated Provider snapshot.
            if self._configuration_version != prepared.configuration_version:
                return
            self._last_smoke_result = BailianSmokeResult(
                attempt_id=attempt_id,
                status="failed",
                completed_at=datetime.now(timezone.utc),
                endpoint=prepared.endpoint,
                model_snapshot=prepared.model_snapshot,
                failure_code=failure_code,
            )
