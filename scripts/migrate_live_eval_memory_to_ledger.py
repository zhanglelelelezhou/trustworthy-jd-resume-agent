from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_service.eval_ledger import (
    SqliteEvalLedger,
    provider_binding_sha256,
)
from agent_service.extract_requirements_eval import (
    ExtractRequirementsEvalWaveResult,
)
from agent_service.provider_setup import SMOKE_EVAL_BUDGET_ACCOUNT_ID


LOCAL_API = "http://127.0.0.1:8000"
LOCAL_HOST = "127.0.0.1:8000"
LOCAL_ORIGIN = "http://127.0.0.1:5173"


@dataclass(frozen=True)
class HistoricalAdjustment:
    adjustment_id: str
    cost_yuan: float
    provenance: str


def _request_json(
    *,
    method: str,
    path: str,
    headers: dict[str, str],
    body: dict[str, object] | None = None,
) -> dict[str, object]:
    data = (
        json.dumps(body, separators=(",", ":")).encode("utf-8")
        if body is not None
        else None
    )
    request = urllib.request.Request(
        f"{LOCAL_API}{path}",
        data=data,
        method=method,
        headers={
            **headers,
            "Content-Type": "application/json; charset=utf-8",
        },
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        parsed = json.loads(response.read().decode("utf-8"))
    if not isinstance(parsed, dict):
        raise RuntimeError("本地 API 没有返回 JSON 对象。")
    return parsed


def _parse_adjustment(value: str) -> HistoricalAdjustment:
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "历史费用格式必须是 adjustment_id:cost_yuan:provenance"
        )
    adjustment_id, raw_cost, provenance = parts
    try:
        cost = float(raw_cost)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("历史费用不是有效数字。") from exc
    if not adjustment_id or cost < 0 or not provenance:
        raise argparse.ArgumentTypeError("历史费用字段不能为空或为负数。")
    return HistoricalAdjustment(adjustment_id, cost, provenance)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "把仍在旧后端内存中的结构化合成 Eval 结果迁入本地持久账本；"
            "不会保存 JD、Prompt、原始模型响应、端点或凭证。"
        )
    )
    parser.add_argument("--expected-run-id", required=True)
    parser.add_argument(
        "--historical-adjustment",
        action="append",
        default=[],
        type=_parse_adjustment,
    )
    parser.add_argument(
        "--confirm-local-ledger-write",
        action="store_true",
        required=True,
    )
    args = parser.parse_args()

    bootstrap = _request_json(
        method="POST",
        path="/api/bootstrap",
        headers={"Host": LOCAL_HOST, "Origin": LOCAL_ORIGIN},
        body={},
    )
    status = _request_json(
        method="GET",
        path="/api/provider-setup",
        headers={
            "Host": LOCAL_HOST,
            "Origin": LOCAL_ORIGIN,
            "x-agent-session": str(bootstrap["session_token"]),
            "x-csrf-token": str(bootstrap["csrf_token"]),
        },
    )
    raw_result = status.get("last_extract_requirements_eval")
    if raw_result is None:
        raise RuntimeError("当前后端内存中没有可迁移的 Eval 结果。")
    result = ExtractRequirementsEvalWaveResult.model_validate(raw_result)
    if result.run_id != args.expected_run_id:
        raise RuntimeError("当前 Eval run_id 与人工确认的迁移目标不一致。")
    endpoint = status.get("endpoint")
    if not isinstance(endpoint, str) or not endpoint:
        raise RuntimeError("当前 Provider 端点不可用，不能建立绑定哈希。")
    binding = provider_binding_sha256(
        provider_id=str(status["provider_id"]),
        endpoint=endpoint,
        model_snapshot=str(status["model_snapshot"]),
        adapter_version=str(status["adapter_version"]),
        privacy_policy_version=str(status["privacy_policy_version"]),
        price_version=str(status["price_version"]),
    )
    ledger = SqliteEvalLedger(
        budget_account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
    )
    for case in result.case_results:
        ledger.record_case_checkpoint(
            account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
            provider_binding_sha256=binding,
            wave_version=result.wave_version,
            plan_sha256=result.plan_sha256,
            tool=result.tool,
            case_id=case.case_id,
            attempt_id=case.attempt_id,
            result_json=case.model_dump_json(),
        )
    ledger.record_wave_result(
        account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
        provider_binding_sha256=binding,
        wave_version=result.wave_version,
        plan_sha256=result.plan_sha256,
        tool=result.tool,
        run_id=result.run_id,
        result_json=result.model_dump_json(),
    )
    ledger.record_budget_adjustment(
        account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
        adjustment_id=f"legacy-live-run-{result.run_id}",
        actual_cost_yuan=result.actual_cost_yuan,
        provenance="structured-local-api-memory-migration",
    )
    for adjustment in args.historical_adjustment:
        ledger.record_budget_adjustment(
            account_id=SMOKE_EVAL_BUDGET_ACCOUNT_ID,
            adjustment_id=adjustment.adjustment_id,
            actual_cost_yuan=adjustment.cost_yuan,
            provenance=adjustment.provenance,
        )
    if not ledger.verify_integrity():
        raise RuntimeError("Eval 账本完整性校验没有通过。")
    print(
        json.dumps(
            {
                "imported_run_id": result.run_id,
                "case_count": len(result.case_results),
                "eval_gate": result.eval_gate,
                "ledger_integrity_verified": True,
                "total_spent_yuan": ledger.total_spent_yuan(
                    SMOKE_EVAL_BUDGET_ACCOUNT_ID
                ),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
