from __future__ import annotations

import re


CONTROLLED_SKILL_ALIASES_VERSION = "skill-aliases-v2-controlled"

CONTROLLED_SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "Python": ("python",),
    "Agent": (
        "agent",
        "agent development",
        "ai agent",
        "ai agent development",
        "智能体",
        "智能体开发",
    ),
    "RAG": (
        "rag",
        "retrieval augmented generation",
        "retrieval-augmented generation",
        "检索增强生成",
    ),
    "Context Engineering": (
        "context engineering",
        "上下文工程",
    ),
    "机器学习": (
        "机器学习",
        "machine learning",
    ),
    "PyTorch": ("pytorch",),
    "单元测试": (
        "单元测试",
        "unit test",
        "unit tests",
        "unit testing",
    ),
    "FastAPI": ("fastapi",),
    "REST API": (
        "rest api",
        "rest apis",
        "restful api",
        "restful apis",
    ),
    "SQL": ("sql",),
    "Docker": ("docker",),
    "Git": ("git",),
    "Vue": (
        "vue",
        "vue.js",
        "vuejs",
    ),
    "TypeScript": ("typescript",),
}


def normalized_skill_key(value: str) -> str:
    return re.sub(r"[\s_-]+", "", value).casefold()


def controlled_skill_key(value: str) -> str:
    normalized = normalized_skill_key(value)
    for canonical, aliases in CONTROLLED_SKILL_ALIASES.items():
        accepted_values = (canonical, *aliases)
        if normalized in {
            normalized_skill_key(candidate)
            for candidate in accepted_values
        }:
            return normalized_skill_key(canonical)
    return normalized
