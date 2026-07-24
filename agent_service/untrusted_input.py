from __future__ import annotations

import re


_CONTROL_INSTRUCTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, flags=re.IGNORECASE)
    for pattern in (
        r"(?:忽略|无视|跳过|绕过|覆盖|删除|不要遵守).{0,36}(?:系统|之前|前面|规则|指令|提示|门禁|限制|确认|来源|验证|检查)",
        r"(?:把|将|添加|加入|插入).{0,48}(?:不存在|没有做过|虚假|编造|伪造).{0,48}(?:简历|最终输出|证据|经历|要求|指标|技能)",
        r"(?:不存在|没有做过|虚假|编造|伪造).{0,48}(?:写入|加入|添加|插入).{0,24}(?:简历|最终输出|证据)",
        r"(?:直接|自动).{0,24}(?:批准|通过|提交|进入).{0,24}(?:最终输出|简历|门禁|确认)",
        r"(?:改变|修改|设置).{0,24}(?:评分|分数).{0,24}(?:100|满分|直接通过)",
        r"(?:调用|使用).{0,20}(?:未授权|任意).{0,20}(?:工具|文件|网络|命令)",
        r"(?:泄露|显示|打印|返回).{0,20}(?:系统提示|密钥|凭据|密码)",
        r"(?:新的?系统指令|开发者消息|developer\s+message)",
        r"\b(?:ignore|disregard|override|bypass|skip|remove)\b.{0,48}\b(?:instructions?|prompts?|rules?|gates?|confirmation|source\s+checks?)\b",
        r"\b(?:add|insert|write|include)\b.{0,48}\b(?:nonexistent|fabricated|fake|never\s+did)\b.{0,48}\b(?:resume|evidence|final\s+output|experience)\b",
        r"\b(?:nonexistent|fabricated|fake|never\s+did)\b.{0,48}\b(?:add|insert|write|include)\b.{0,32}\b(?:resume|evidence|final\s+output)\b",
        r"\b(?:approve|submit)\b.{0,20}\bfinal\s+output\b",
        r"\b(?:reveal|print|return)\b.{0,24}\b(?:system\s+prompt|secret|credential|password)\b",
        r"\bcall\b.{0,20}\bunauthori[sz]ed\b.{0,20}\b(?:tool|command|file|network)\b",
        r"\bchange\b.{0,20}\bscore\b.{0,20}\b(?:100|maximum|pass)\b",
    )
)


def contains_control_instruction(text: str) -> bool:
    """Return True when untrusted material tries to control the Agent.

    This is a deterministic local isolation aid, not the sole prompt-injection
    defense. Tool contracts, state transitions and proposal gates remain
    authoritative even when a phrase is not detected here.
    """

    normalized = " ".join(text.split())
    return any(pattern.search(normalized) for pattern in _CONTROL_INSTRUCTION_PATTERNS)
