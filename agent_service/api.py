from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import Depends, FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .application import AgentCoordinator
from .clarification_questions_eval import (
    ClarificationQuestionsEvalWavePreview,
    ClarificationQuestionsEvalWaveResult,
    RunClarificationQuestionsEvalWaveRequest,
)
from .domain import (
    BootstrapResponse,
    ConfirmFinalTextRequest,
    ConfirmRequirementsRequest,
    CreateSessionResponse,
    EditResumeDraftRequest,
    LockOptimizationPlanRequest,
    PdfExportRequest,
    ReopenClarificationQuestionRequest,
    SubmitClarificationRoundRequest,
    SubmitMaterialsRequest,
    SubmitOptimizationDecisionsRequest,
    SubmitReopenedClarificationAnswerRequest,
)
from .errors import AgentServiceError
from .file_ingestion import (
    ConfirmFileImportRequest,
    FileImportResponse,
    SafeFileIngestionService,
    decode_file_name_header,
)
from .extract_requirements_eval import (
    ExtractRequirementsEvalWavePreview,
    ExtractRequirementsEvalWaveResult,
    RunExtractRequirementsEvalWaveRequest,
)
from .match_requirements_eval import (
    MatchRequirementsEvalWavePreview,
    MatchRequirementsEvalWaveResult,
    RunMatchRequirementsEvalWaveRequest,
)
from .optimization_plan_eval import (
    OptimizationPlanEvalPreview,
    OptimizationPlanEvalWaveResult,
    RunOptimizationPlanEvalWaveRequest,
)
from .persistence import (
    DeleteSavedProjectRequest,
    DeleteSavedProjectResponse,
    EncryptedProjectStore,
    OpenSavedProjectRequest,
    OpenSavedProjectResponse,
    SaveProjectRequest,
    SavedProjectListResponse,
    SavedProjectResponse,
)
from .provider_setup import (
    BailianSmokePreview,
    BailianSmokeResult,
    BailianSetupStatus,
    ConfigureBailianRequest,
    DeleteBailianConfigurationRequest,
    GrantBailianConsentRequest,
    ProviderSetupService,
    RevokeBailianConsentRequest,
    RunBailianSmokeRequest,
)
from .targeted_resume_eval import (
    RunTargetedResumeEvalWaveRequest,
    TargetedResumeEvalPreview,
    TargetedResumeEvalWaveResult,
)
from .resume_evidence_eval import (
    ResumeEvidenceEvalWavePreview,
    ResumeEvidenceEvalWaveResult,
    RunResumeEvidenceEvalWaveRequest,
)
from .reviewer_eval import (
    ReviewerEvalPreview,
    ReviewerEvalWaveResult,
    RunReviewerEvalWaveRequest,
)
from .recovery_drill import SyntheticSixStepRecoveryDrillResult
from .single_case_executor import SyntheticSingleCaseExecutorDrillResult
from .execution_control import SyntheticNodeExecutionControlDrillResult
from .node_transaction import SyntheticNodeTransactionDrillResult
from .single_node_canary import SingleNodeCanaryPreview
from .single_node_canary_execution import (
    RunSingleNodeCanaryRequest,
    SingleNodeCanaryExecutionPreview,
    SingleNodeCanaryRunResult,
)
from .single_case_six_step_preflight import SingleCaseSixStepLivePreflight
from .single_case_execution_bootstrap import SingleCaseExecutionBootstrapPreview
from .single_case_checkpoint_handoff import (
    CommitSingleCaseCheckpointHandoffRequest,
    SingleCaseCheckpointHandoffResult,
)
from .single_case_next_node_execution import (
    RunSingleCaseNextNodeRequest,
    SingleCaseNextNodeExecutionPreview,
    SingleCaseNextNodeRunResult,
)
from .single_case_match_node_execution import (
    RunSingleCaseMatchNodeRequest,
    SingleCaseMatchNodeExecutionPreview,
    SingleCaseMatchNodeRunResult,
)
from .single_case_score_node_execution import (
    RunSingleCaseScoreNodeRequest,
    SingleCaseScoreNodeExecutionPreview,
    SingleCaseScoreNodeRunResult,
)
from .single_case_questions_node_preflight import (
    SingleCaseQuestionsNodePreflight,
)
from .single_case_questions_node_execution import (
    RunSingleCaseQuestionsNodeRequest,
    SingleCaseQuestionsNodeExecutionPreview,
    SingleCaseQuestionsNodeRunResult,
)
from .single_case_first_answer_preflight import (
    SingleCaseFirstAnswerPreflight,
)
from .six_step_eval import SyntheticSixStepEvalContractPreview
from .six_step_execution import SyntheticSixStepExecutionEnvelopePreview
from .security import (
    LocalSecuritySettings,
    LaunchSessionSecurity,
    is_loopback_client,
    normalized_authority,
)
from .user_evidence_eval import (
    RunUserEvidenceEvalWaveRequest,
    UserEvidenceEvalWavePreview,
    UserEvidenceEvalWaveResult,
)


ALLOWED_METHODS = {"GET", "POST", "OPTIONS"}
ALLOWED_REQUEST_HEADERS = {
    "content-type",
    "x-agent-session",
    "x-csrf-token",
    "x-agent-filename-b64",
    "x-agent-synthetic-acknowledged",
}
FORWARDED_HEADERS = {"forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto"}


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
        headers={"Cache-Control": "no-store"},
    )


def create_app(
    *,
    coordinator: AgentCoordinator | None = None,
    settings: LocalSecuritySettings | None = None,
    launch_security: LaunchSessionSecurity | None = None,
    file_ingestion_service: SafeFileIngestionService | None = None,
    project_store: EncryptedProjectStore | None = None,
    provider_setup_service: ProviderSetupService | None = None,
) -> FastAPI:
    coordinator = coordinator or AgentCoordinator()
    settings = settings or LocalSecuritySettings()
    launch_security = launch_security or LaunchSessionSecurity()
    file_ingestion_service = file_ingestion_service or SafeFileIngestionService(
        security_event_sink=coordinator.record_security_event,
    )
    project_store = project_store or EncryptedProjectStore()
    provider_setup_service = provider_setup_service or ProviderSetupService()
    app = FastAPI(
        title="JD Resume Agent Synthetic MVP",
        debug=False,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.exception_handler(AgentServiceError)
    async def handle_agent_error(_request: Request, exc: AgentServiceError) -> JSONResponse:
        return _error_response(exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return _error_response(422, "request_invalid", "请求结构不符合当前 API 合同。")

    @app.middleware("http")
    async def enforce_local_boundary(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        origin = request.headers.get("origin", "")
        if not is_loopback_client(request):
            return _error_response(403, "loopback_required", "本地 Agent 只接受回环客户端。")
        if any(name in request.headers for name in FORWARDED_HEADERS):
            return _error_response(400, "forwarded_header_rejected", "本地 Agent 不接受转发头。")
        try:
            host, port = normalized_authority(request)
        except ValueError:
            return _error_response(400, "host_rejected", "Host 不是允许的本地服务地址。")
        if host not in settings.allowed_hosts or port not in settings.allowed_ports:
            return _error_response(400, "host_rejected", "Host 不是允许的本地服务地址。")
        if origin not in settings.allowed_origins:
            return _error_response(403, "origin_rejected", "请求来源不在本地前端允许列表中。")

        if request.method == "OPTIONS":
            requested_method = request.headers.get("access-control-request-method", "").upper()
            requested_headers = {
                item.strip().casefold()
                for item in request.headers.get("access-control-request-headers", "").split(",")
                if item.strip()
            }
            if requested_method not in ALLOWED_METHODS or not requested_headers.issubset(ALLOWED_REQUEST_HEADERS):
                return _error_response(403, "preflight_rejected", "跨端口预检请求超出允许范围。")
            response: Response = Response(status_code=204)
        else:
            if request.method not in ALLOWED_METHODS:
                return _error_response(405, "method_rejected", "当前 HTTP 方法未开放。")
            if request.method == "POST":
                media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().casefold()
                is_file_upload = request.url.path.endswith("/files/parse")
                expected_media_type = "application/octet-stream" if is_file_upload else "application/json"
                if media_type != expected_media_type:
                    return _error_response(415, "content_type_rejected", "状态修改只接受 JSON 请求。")
                if is_file_upload:
                    content_length = request.headers.get("content-length")
                    if content_length:
                        try:
                            declared_length = int(content_length)
                        except ValueError:
                            return _error_response(400, "content_length_invalid", "文件长度标头无效。")
                        if declared_length > file_ingestion_service.limits.max_file_bytes:
                            return _error_response(413, "file_size_limit_exceeded", "文件超过大小上限。")
            response = await call_next(request)

        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = ", ".join(sorted(ALLOWED_REQUEST_HEADERS))
        response.headers["Cache-Control"] = "no-store"
        response.headers.append("Vary", "Origin")
        return response

    def require_launch_session(request: Request) -> None:
        launch_security.verify_request(request)

    @app.post("/api/bootstrap", response_model=BootstrapResponse)
    def bootstrap() -> BootstrapResponse:
        return BootstrapResponse(
            session_token=launch_security.session_token,
            csrf_token=launch_security.csrf_token,
            mode="synthetic_mock",
        )

    @app.post(
        "/api/sessions",
        response_model=CreateSessionResponse,
        status_code=status.HTTP_201_CREATED,
        dependencies=[Depends(require_launch_session)],
    )
    def create_session() -> CreateSessionResponse:
        return CreateSessionResponse(session=coordinator.create_session())

    @app.get(
        "/api/provider-setup",
        response_model=BailianSetupStatus,
        dependencies=[Depends(require_launch_session)],
    )
    def get_provider_setup() -> BailianSetupStatus:
        return provider_setup_service.status()

    @app.post(
        "/api/provider-setup/configure",
        response_model=BailianSetupStatus,
        dependencies=[Depends(require_launch_session)],
    )
    def configure_provider(request: ConfigureBailianRequest) -> BailianSetupStatus:
        return provider_setup_service.configure(request)

    @app.post(
        "/api/provider-setup/consent",
        response_model=BailianSetupStatus,
        dependencies=[Depends(require_launch_session)],
    )
    def grant_provider_consent(request: GrantBailianConsentRequest) -> BailianSetupStatus:
        return provider_setup_service.grant_consent(request)

    @app.post(
        "/api/provider-setup/consent/revoke",
        response_model=BailianSetupStatus,
        dependencies=[Depends(require_launch_session)],
    )
    def revoke_provider_consent(request: RevokeBailianConsentRequest) -> BailianSetupStatus:
        return provider_setup_service.revoke_consent(request)

    @app.post(
        "/api/provider-setup/delete",
        response_model=BailianSetupStatus,
        dependencies=[Depends(require_launch_session)],
    )
    def delete_provider_configuration(
        request: DeleteBailianConfigurationRequest,
    ) -> BailianSetupStatus:
        return provider_setup_service.delete_configuration(request)

    @app.post(
        "/api/provider-setup/smoke/prepare",
        response_model=BailianSmokePreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_provider_smoke() -> BailianSmokePreview:
        return provider_setup_service.prepare_smoke()

    @app.post(
        "/api/provider-setup/smoke/run",
        response_model=BailianSmokeResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_provider_smoke(request: RunBailianSmokeRequest) -> BailianSmokeResult:
        return provider_setup_service.run_smoke(request)

    @app.post(
        "/api/provider-setup/eval/extract-job-requirements/prepare",
        response_model=ExtractRequirementsEvalWavePreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_extract_job_requirements_eval() -> ExtractRequirementsEvalWavePreview:
        return provider_setup_service.prepare_extract_requirements_eval()

    @app.post(
        "/api/provider-setup/eval/extract-job-requirements/run",
        response_model=ExtractRequirementsEvalWaveResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_extract_job_requirements_eval(
        request: RunExtractRequirementsEvalWaveRequest,
    ) -> ExtractRequirementsEvalWaveResult:
        return provider_setup_service.run_extract_requirements_eval(request)

    @app.post(
        "/api/provider-setup/eval/extract-resume-evidence/prepare",
        response_model=ResumeEvidenceEvalWavePreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_extract_resume_evidence_eval(
    ) -> ResumeEvidenceEvalWavePreview:
        return provider_setup_service.prepare_resume_evidence_eval()

    @app.post(
        "/api/provider-setup/eval/extract-resume-evidence/run",
        response_model=ResumeEvidenceEvalWaveResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_extract_resume_evidence_eval(
        request: RunResumeEvidenceEvalWaveRequest,
    ) -> ResumeEvidenceEvalWaveResult:
        return provider_setup_service.run_resume_evidence_eval(request)

    @app.post(
        "/api/provider-setup/eval/match-requirements-to-evidence/prepare",
        response_model=MatchRequirementsEvalWavePreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_match_requirements_to_evidence_eval(
    ) -> MatchRequirementsEvalWavePreview:
        return provider_setup_service.prepare_match_requirements_eval()

    @app.post(
        "/api/provider-setup/eval/match-requirements-to-evidence/run",
        response_model=MatchRequirementsEvalWaveResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_match_requirements_to_evidence_eval(
        request: RunMatchRequirementsEvalWaveRequest,
    ) -> MatchRequirementsEvalWaveResult:
        return provider_setup_service.run_match_requirements_eval(request)

    @app.post(
        "/api/provider-setup/eval/generate-clarification-questions/prepare",
        response_model=ClarificationQuestionsEvalWavePreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_generate_clarification_questions_eval(
    ) -> ClarificationQuestionsEvalWavePreview:
        return provider_setup_service.prepare_clarification_questions_eval()

    @app.post(
        "/api/provider-setup/eval/generate-clarification-questions/run",
        response_model=ClarificationQuestionsEvalWaveResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_generate_clarification_questions_eval(
        request: RunClarificationQuestionsEvalWaveRequest,
    ) -> ClarificationQuestionsEvalWaveResult:
        return provider_setup_service.run_clarification_questions_eval(
            request
        )

    @app.post(
        "/api/provider-setup/eval/validate-user-evidence/prepare",
        response_model=UserEvidenceEvalWavePreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_validate_user_evidence_eval(
    ) -> UserEvidenceEvalWavePreview:
        return provider_setup_service.prepare_user_evidence_eval()

    @app.post(
        "/api/provider-setup/eval/validate-user-evidence/run",
        response_model=UserEvidenceEvalWaveResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_validate_user_evidence_eval(
        request: RunUserEvidenceEvalWaveRequest,
    ) -> UserEvidenceEvalWaveResult:
        return provider_setup_service.run_user_evidence_eval(request)

    @app.post(
        "/api/provider-setup/eval/generate-resume-optimization-plan/prepare",
        response_model=OptimizationPlanEvalPreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_generate_resume_optimization_plan_eval(
    ) -> OptimizationPlanEvalPreview:
        return provider_setup_service.prepare_optimization_plan_eval()

    @app.post(
        "/api/provider-setup/eval/generate-resume-optimization-plan/run",
        response_model=OptimizationPlanEvalWaveResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_generate_resume_optimization_plan_eval(
        request: RunOptimizationPlanEvalWaveRequest,
    ) -> OptimizationPlanEvalWaveResult:
        return provider_setup_service.run_optimization_plan_eval(request)

    @app.post(
        "/api/provider-setup/eval/generate-targeted-resume/prepare",
        response_model=TargetedResumeEvalPreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_generate_targeted_resume_eval(
    ) -> TargetedResumeEvalPreview:
        return provider_setup_service.prepare_targeted_resume_eval()

    @app.post(
        "/api/provider-setup/eval/generate-targeted-resume/run",
        response_model=TargetedResumeEvalWaveResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_generate_targeted_resume_eval(
        request: RunTargetedResumeEvalWaveRequest,
    ) -> TargetedResumeEvalWaveResult:
        return provider_setup_service.run_targeted_resume_eval(request)

    @app.post(
        "/api/provider-setup/eval/review-resume-and-generate-defense-pack/prepare",
        response_model=ReviewerEvalPreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_reviewer_eval() -> ReviewerEvalPreview:
        return provider_setup_service.prepare_reviewer_eval()

    @app.post(
        "/api/provider-setup/eval/review-resume-and-generate-defense-pack/run",
        response_model=ReviewerEvalWaveResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_reviewer_eval(
        request: RunReviewerEvalWaveRequest,
    ) -> ReviewerEvalWaveResult:
        return provider_setup_service.run_reviewer_eval(request)

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/contract-preview",
        response_model=SyntheticSixStepEvalContractPreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_synthetic_six_step_eval_contract(
    ) -> SyntheticSixStepEvalContractPreview:
        return provider_setup_service.prepare_synthetic_six_step_eval_contract()

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/execution-envelope-preview",
        response_model=SyntheticSixStepExecutionEnvelopePreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_synthetic_six_step_execution_envelope(
    ) -> SyntheticSixStepExecutionEnvelopePreview:
        return (
            provider_setup_service
            .prepare_synthetic_six_step_execution_envelope()
        )

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/recovery-drill",
        response_model=SyntheticSixStepRecoveryDrillResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_synthetic_six_step_recovery_drill(
    ) -> SyntheticSixStepRecoveryDrillResult:
        return provider_setup_service.run_synthetic_six_step_recovery_drill()

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/executor-drill",
        response_model=SyntheticSingleCaseExecutorDrillResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_synthetic_single_case_executor_drill(
    ) -> SyntheticSingleCaseExecutorDrillResult:
        return provider_setup_service.run_synthetic_single_case_executor_drill()

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/execution-control-drill",
        response_model=SyntheticNodeExecutionControlDrillResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_synthetic_node_execution_control_drill(
    ) -> SyntheticNodeExecutionControlDrillResult:
        return provider_setup_service.run_synthetic_node_execution_control_drill()

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/node-transaction-drill",
        response_model=SyntheticNodeTransactionDrillResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_synthetic_node_transaction_drill(
    ) -> SyntheticNodeTransactionDrillResult:
        return provider_setup_service.run_synthetic_node_transaction_drill()

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/single-node-canary-preview",
        response_model=SingleNodeCanaryPreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_single_node_canary_preview(
    ) -> SingleNodeCanaryPreview:
        return provider_setup_service.prepare_single_node_canary_preview()

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/"
        "single-node-canary/prepare",
        response_model=SingleNodeCanaryExecutionPreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_single_node_canary_execution(
    ) -> SingleNodeCanaryExecutionPreview:
        return provider_setup_service.prepare_single_node_canary_execution()

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/"
        "single-node-canary/run",
        response_model=SingleNodeCanaryRunResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_single_node_canary(
        request: RunSingleNodeCanaryRequest,
    ) -> SingleNodeCanaryRunResult:
        return provider_setup_service.run_single_node_canary(request)

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/"
        "single-case-live-preflight",
        response_model=SingleCaseSixStepLivePreflight,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_single_case_six_step_live_preflight(
    ) -> SingleCaseSixStepLivePreflight:
        return provider_setup_service.prepare_single_case_six_step_preflight()

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/"
        "single-case-execution-bootstrap-preview",
        response_model=SingleCaseExecutionBootstrapPreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_single_case_execution_bootstrap_preview(
    ) -> SingleCaseExecutionBootstrapPreview:
        return (
            provider_setup_service
            .prepare_single_case_execution_bootstrap_preview()
        )

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/"
        "single-case-checkpoint-handoff/commit",
        response_model=SingleCaseCheckpointHandoffResult,
        dependencies=[Depends(require_launch_session)],
    )
    def commit_single_case_checkpoint_handoff(
        request: CommitSingleCaseCheckpointHandoffRequest,
    ) -> SingleCaseCheckpointHandoffResult:
        return provider_setup_service.commit_single_case_checkpoint_handoff(
            request
        )

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/"
        "single-case-next-node/prepare",
        response_model=SingleCaseNextNodeExecutionPreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_single_case_next_node_execution(
    ) -> SingleCaseNextNodeExecutionPreview:
        return provider_setup_service.prepare_single_case_next_node_execution()

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/"
        "single-case-next-node/run",
        response_model=SingleCaseNextNodeRunResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_single_case_next_node(
        request: RunSingleCaseNextNodeRequest,
    ) -> SingleCaseNextNodeRunResult:
        return provider_setup_service.run_single_case_next_node(request)

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/"
        "single-case-match-node/prepare",
        response_model=SingleCaseMatchNodeExecutionPreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_single_case_match_node_execution(
    ) -> SingleCaseMatchNodeExecutionPreview:
        return (
            provider_setup_service
            .prepare_single_case_match_node_execution()
        )

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/"
        "single-case-match-node/run",
        response_model=SingleCaseMatchNodeRunResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_single_case_match_node(
        request: RunSingleCaseMatchNodeRequest,
    ) -> SingleCaseMatchNodeRunResult:
        return provider_setup_service.run_single_case_match_node(request)

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/"
        "single-case-score-node/prepare",
        response_model=SingleCaseScoreNodeExecutionPreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_single_case_score_node_execution(
    ) -> SingleCaseScoreNodeExecutionPreview:
        return provider_setup_service.prepare_single_case_score_node_execution()

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/"
        "single-case-score-node/run",
        response_model=SingleCaseScoreNodeRunResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_single_case_score_node(
        request: RunSingleCaseScoreNodeRequest,
    ) -> SingleCaseScoreNodeRunResult:
        return provider_setup_service.run_single_case_score_node(request)

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/"
        "single-case-questions-node/preflight",
        response_model=SingleCaseQuestionsNodePreflight,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_single_case_questions_node_preflight(
    ) -> SingleCaseQuestionsNodePreflight:
        return (
            provider_setup_service
            .prepare_single_case_questions_node_preflight()
        )

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/"
        "single-case-questions-node/execute/prepare",
        response_model=SingleCaseQuestionsNodeExecutionPreview,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_single_case_questions_node_execution(
    ) -> SingleCaseQuestionsNodeExecutionPreview:
        return provider_setup_service.prepare_single_case_questions_node_execution()

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/"
        "single-case-questions-node/execute/run",
        response_model=SingleCaseQuestionsNodeRunResult,
        dependencies=[Depends(require_launch_session)],
    )
    def run_single_case_questions_node(
        request: RunSingleCaseQuestionsNodeRequest,
    ) -> SingleCaseQuestionsNodeRunResult:
        return provider_setup_service.run_single_case_questions_node(request)

    @app.post(
        "/api/provider-setup/eval/synthetic-six-step/"
        "single-case-first-answer/preflight",
        response_model=SingleCaseFirstAnswerPreflight,
        dependencies=[Depends(require_launch_session)],
    )
    def prepare_single_case_first_answer_preflight(
    ) -> SingleCaseFirstAnswerPreflight:
        return (
            provider_setup_service
            .prepare_single_case_first_answer_preflight()
        )

    @app.get(
        "/api/sessions/{session_id}",
        response_model=CreateSessionResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def get_session(session_id: str) -> CreateSessionResponse:
        return CreateSessionResponse(session=coordinator.get_session(session_id))

    @app.get(
        "/api/saved-projects",
        response_model=SavedProjectListResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def list_saved_projects() -> SavedProjectListResponse:
        return SavedProjectListResponse(projects=project_store.list_projects())

    @app.post(
        "/api/sessions/{session_id}/save",
        response_model=SavedProjectResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def save_project(
        session_id: str,
        request: SaveProjectRequest,
    ) -> SavedProjectResponse:
        session = coordinator.get_session(session_id)
        return SavedProjectResponse(project=project_store.save_session(session, request))

    @app.post(
        "/api/saved-projects/{project_id}/open",
        response_model=OpenSavedProjectResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def open_saved_project(
        project_id: str,
        request: OpenSavedProjectRequest,
    ) -> OpenSavedProjectResponse:
        project, snapshot = project_store.open_project(project_id, request)
        return OpenSavedProjectResponse(
            project=project,
            session=coordinator.restore_session(snapshot),
        )

    @app.post(
        "/api/saved-projects/{project_id}/delete",
        response_model=DeleteSavedProjectResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def delete_saved_project(
        project_id: str,
        request: DeleteSavedProjectRequest,
    ) -> DeleteSavedProjectResponse:
        result = project_store.delete_project(project_id, request)
        coordinator.delete_session_if_present(result.source_session_id)
        file_ingestion_service.delete_session(result.source_session_id)
        return result

    @app.post(
        "/api/sessions/{session_id}/files/parse",
        response_model=FileImportResponse,
        dependencies=[Depends(require_launch_session)],
    )
    async def parse_uploaded_file(session_id: str, request: Request) -> FileImportResponse:
        coordinator.get_session(session_id)
        if request.headers.get("x-agent-synthetic-acknowledged", "").casefold() != "true":
            raise AgentServiceError(
                "synthetic_only_boundary",
                "当前阶段只允许导入已明确确认为虚构内容的学习材料。",
                409,
            )
        encoded_file_name = request.headers.get("x-agent-filename-b64", "")
        if not encoded_file_name:
            raise AgentServiceError("file_name_missing", "文件上传缺少安全文件名标头。", 422)
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > file_ingestion_service.limits.max_file_bytes:
                raise AgentServiceError("file_size_limit_exceeded", "文件超过大小上限。", 413)
        preview = file_ingestion_service.parse(
            session_id=session_id,
            original_file_name=decode_file_name_header(encoded_file_name),
            data=bytes(body),
        )
        return FileImportResponse(preview=preview)

    @app.post(
        "/api/sessions/{session_id}/files/{import_id}/confirm",
        response_model=FileImportResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def confirm_uploaded_file(
        session_id: str,
        import_id: str,
        request: ConfirmFileImportRequest,
    ) -> FileImportResponse:
        coordinator.get_session(session_id)
        preview = file_ingestion_service.confirm(
            session_id=session_id,
            import_id=import_id,
            content_sha256=request.content_sha256,
        )
        coordinator.record_file_import_confirmation(session_id, import_id)
        return FileImportResponse(preview=preview)

    @app.post(
        "/api/sessions/{session_id}/materials",
        response_model=CreateSessionResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def submit_materials(
        session_id: str,
        request: SubmitMaterialsRequest,
    ) -> CreateSessionResponse:
        return CreateSessionResponse(
            session=coordinator.submit_materials(session_id, request)
        )

    @app.post(
        "/api/sessions/{session_id}/requirements/confirm",
        response_model=CreateSessionResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def confirm_requirements(
        session_id: str,
        request: ConfirmRequirementsRequest,
    ) -> CreateSessionResponse:
        return CreateSessionResponse(
            session=coordinator.confirm_requirements(session_id, request)
        )

    @app.post(
        "/api/sessions/{session_id}/clarification/start",
        response_model=CreateSessionResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def start_clarification(session_id: str) -> CreateSessionResponse:
        return CreateSessionResponse(
            session=coordinator.start_clarification(session_id)
        )

    @app.post(
        "/api/sessions/{session_id}/clarification/rounds",
        response_model=CreateSessionResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def submit_clarification_round(
        session_id: str,
        request: SubmitClarificationRoundRequest,
    ) -> CreateSessionResponse:
        return CreateSessionResponse(
            session=coordinator.submit_clarification_round(session_id, request)
        )

    @app.post(
        "/api/sessions/{session_id}/clarification/questions/reopen",
        response_model=CreateSessionResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def reopen_clarification_question(
        session_id: str,
        request: ReopenClarificationQuestionRequest,
    ) -> CreateSessionResponse:
        return CreateSessionResponse(
            session=coordinator.reopen_clarification_question(session_id, request)
        )

    @app.post(
        "/api/sessions/{session_id}/clarification/questions/reopened-answer",
        response_model=CreateSessionResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def submit_reopened_clarification_answer(
        session_id: str,
        request: SubmitReopenedClarificationAnswerRequest,
    ) -> CreateSessionResponse:
        return CreateSessionResponse(
            session=coordinator.submit_reopened_clarification_answer(
                session_id,
                request,
            )
        )

    @app.post(
        "/api/sessions/{session_id}/optimization-plan/generate",
        response_model=CreateSessionResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def generate_optimization_plan(session_id: str) -> CreateSessionResponse:
        return CreateSessionResponse(
            session=coordinator.generate_optimization_plan(session_id)
        )

    @app.post(
        "/api/sessions/{session_id}/optimization-plan/decisions",
        response_model=CreateSessionResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def submit_optimization_decisions(
        session_id: str,
        request: SubmitOptimizationDecisionsRequest,
    ) -> CreateSessionResponse:
        return CreateSessionResponse(
            session=coordinator.submit_optimization_decisions(session_id, request)
        )

    @app.post(
        "/api/sessions/{session_id}/optimization-plan/lock",
        response_model=CreateSessionResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def lock_optimization_plan(
        session_id: str,
        request: LockOptimizationPlanRequest,
    ) -> CreateSessionResponse:
        return CreateSessionResponse(
            session=coordinator.lock_optimization_plan(session_id, request)
        )

    @app.post(
        "/api/sessions/{session_id}/resume/generate",
        response_model=CreateSessionResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def generate_targeted_resume(session_id: str) -> CreateSessionResponse:
        return CreateSessionResponse(
            session=coordinator.generate_targeted_resume(session_id)
        )

    @app.post(
        "/api/sessions/{session_id}/resume/edit",
        response_model=CreateSessionResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def edit_resume_draft(
        session_id: str,
        request: EditResumeDraftRequest,
    ) -> CreateSessionResponse:
        return CreateSessionResponse(
            session=coordinator.edit_resume_draft(session_id, request)
        )

    @app.post(
        "/api/sessions/{session_id}/review/run",
        response_model=CreateSessionResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def review_resume(session_id: str) -> CreateSessionResponse:
        return CreateSessionResponse(session=coordinator.review_resume(session_id))

    @app.post(
        "/api/sessions/{session_id}/review/defense-pack/retry",
        response_model=CreateSessionResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def retry_defense_pack(session_id: str) -> CreateSessionResponse:
        return CreateSessionResponse(session=coordinator.retry_defense_pack(session_id))

    @app.post(
        "/api/sessions/{session_id}/final-output/confirm",
        response_model=CreateSessionResponse,
        dependencies=[Depends(require_launch_session)],
    )
    def confirm_final_text(
        session_id: str,
        request: ConfirmFinalTextRequest,
    ) -> CreateSessionResponse:
        return CreateSessionResponse(
            session=coordinator.confirm_final_text(session_id, request)
        )

    @app.post(
        "/api/sessions/{session_id}/exports/pdf",
        response_class=Response,
        dependencies=[Depends(require_launch_session)],
    )
    def export_resume_pdf(
        session_id: str,
        request: PdfExportRequest,
    ) -> Response:
        session, pdf_bytes, filename = coordinator.export_resume_pdf(session_id, request)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Agent-State-Version": str(session.state_version),
            },
        )

    return app


app = create_app()
