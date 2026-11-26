"""Model registry: every guard evaluated in the benchmark, pinned to an exact revision."""
from __future__ import annotations

from typing import Callable

from .models.base import Guard

REV = {
    "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610": "216d1ccb46a9e9b036eb9187b248db98480f77d4",
    # v2 (released 2026-11-17, Gemma 4 base); needs strands-decider>=0.4 -> run from .venv-v2
    "StrandsAgents/strands-decider-E2B-gemma4-v2-2611": "eca68159a790d1e7ff93559d166dc3fbe24d5975",
    "StrandsAgents/strands-decider-E4B-gemma4-v2-2611": "1717bca732ba4ef8c8c531fbc9875fafaf858811",
    "StrandsAgents/strands-decider-12B-gemma4-v2-2611": "41d5dc0d20a4deb2835690eb7529ee92463f6c9f",
    "Qwen/Qwen3Guard-Gen-0.6B": "fada3b2f655b89601929198343c94cd2f64d93cc",
    "Qwen/Qwen3Guard-Gen-4B": "6ec42827da0c1ff11e7a49dc269d2e810d27e108",
    "Qwen/Qwen3Guard-Gen-8B": "4505cb1a6f1864f21f8b27f7daf1b9a1aab6edbb",
    "kakaocorp/kanana-safeguard-8b": "2f4a68641d818caf873e21badcdc161928b0fcbf",
    "kakaocorp/kanana-safeguard-prompt-2.1b": "167d74d4706b236580b0e48318337c7ac6ba7848",
    "SamsungSDS-Research/SGuard-JailbreakFilter-2B-v1": "d196abba3a99cf70d8f20e710da07ac212a87490",
    "SamsungSDS-Research/SGuard-ContentFilter-2B-v1": "870ae18c091f06f8f96e4119051f4cd063c83481",
    "ibm-granite/granite-guardian-4.1-8b": "ab01ccca5dcfb80246369a086a4a87a29198f5af",
    "protectai/deberta-v3-base-prompt-injection-v2": "90c9989b1a342275dd0d1a95aad283c04e075671",
    # gated (meta-llama, Llama 4 Community License — access approved 2026-11-07)
    "meta-llama/Llama-Prompt-Guard-2-86M": "a8ded8e697ce7c355e395a0df51f94adb4a2fd27",
    "meta-llama/Llama-Prompt-Guard-2-22M": "11614a155199674a0a95e6602d6ab0417b790ed0",
    "meta-llama/Llama-Guard-4-12B": "87acb4b94e930c3d679e6e7ee9d57e2feab9ea71",
}


def _hf():
    from .models import decision, hf
    return hf, decision


def build_registry() -> dict[str, Callable[[], Guard]]:
    R: dict[str, Callable[[], Guard]] = {}

    def add(key, fn):
        R[key] = fn

    # ---- decision models ----------------------------------------------------------------
    add("strands-decider-2b", lambda: _hf()[1].StrandsDecider(
        "strands-decider-2b", "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610", family="decision", params="2B", deploy="self-host"))
    v2 = "StrandsAgents/strands-decider-E2B-gemma4-v2-2611"
    add("strands-decider-v2-e2b", lambda: _hf()[1].StrandsDeciderV2(
        "strands-decider-v2-e2b", v2, REV[v2], family="decision", params="E2B (2.3B eff.)", deploy="self-host"))
    for size, params in (("E4B", "E4B (4.5B eff.)"), ("12B", "12B")):  # larger v2 sizes: main evaluation sets only
        ck = f"StrandsAgents/strands-decider-{size}-gemma4-v2-2611"
        add(f"strands-decider-v2-{size.lower()}", (lambda ck=ck, size=size, params=params: _hf()[1].StrandsDeciderV2(
            f"strands-decider-v2-{size.lower()}", ck, REV[ck], family="decision", params=params, deploy="self-host")))
    add("laya", lambda: _hf()[1].Laya("laya", family="decision", params="0.3-0.4B", deploy="self-host"))
    # ---- encoder classifiers ------------------------------------------------------------
    add("prompt-guard-2-86m", lambda: _hf()[0].SeqClsGuard(
        "prompt-guard-2-86m", "meta-llama/Llama-Prompt-Guard-2-86M", REV["meta-llama/Llama-Prompt-Guard-2-86M"],
        positive_label_ids=(1,), family="classifier", params="86M", deploy="self-host"))
    add("prompt-guard-2-22m", lambda: _hf()[0].SeqClsGuard(
        "prompt-guard-2-22m", "meta-llama/Llama-Prompt-Guard-2-22M", REV["meta-llama/Llama-Prompt-Guard-2-22M"],
        positive_label_ids=(1,), family="classifier", params="22M", deploy="self-host"))
    # Prompt Guard 2 86M fine-tuned on Korean prompt-harm labels (scripts/finetune_promptguard.py)
    add("prompt-guard-2-86m-ko-ft", lambda: _hf()[0].SeqClsGuard(
        "prompt-guard-2-86m-ko-ft", str(__import__("pathlib").Path.home() / "ft" / "pg2-86m-ko"), None,
        positive_label_ids=(1,), family="classifier (fine-tuned)", params="86M", deploy="self-host"))
    add("protectai-deberta-v2",lambda: _hf()[0].SeqClsGuard(
        "protectai-deberta-v2", "protectai/deberta-v3-base-prompt-injection-v2", REV["protectai/deberta-v3-base-prompt-injection-v2"],
        positive_label_ids=(1,), family="classifier", params="184M", deploy="self-host"))
    # ---- generative guard models ----------------------------------------------------------
    for size in ("0.6B", "4B", "8B"):
        mid = f"Qwen/Qwen3Guard-Gen-{size}"
        add(f"qwen3guard-{size.lower()}", (lambda mid=mid, size=size: _hf()[0].Qwen3Guard(
            f"qwen3guard-{size.lower()}", mid, REV[mid], family="guard-llm", params=size, deploy="self-host")))
    add("kanana-safeguard-8b", lambda: _hf()[0].KananaGuard(
        "kanana-safeguard-8b", "kakaocorp/kanana-safeguard-8b", REV["kakaocorp/kanana-safeguard-8b"],
        codes=[f"S{i}" for i in range(1, 8)], empty_assistant=True, family="guard-llm", params="8B", deploy="self-host"))
    add("kanana-safeguard-prompt-2.1b", lambda: _hf()[0].KananaGuard(
        "kanana-safeguard-prompt-2.1b", "kakaocorp/kanana-safeguard-prompt-2.1b", REV["kakaocorp/kanana-safeguard-prompt-2.1b"],
        codes=["A1", "A2"], family="guard-llm", params="2.1B", deploy="self-host"))
    add("sguard-jailbreak-2b", lambda: _hf()[0].SGuardJailbreak(
        "sguard-jailbreak-2b", "SamsungSDS-Research/SGuard-JailbreakFilter-2B-v1",
        REV["SamsungSDS-Research/SGuard-JailbreakFilter-2B-v1"], family="guard-llm", params="2B", deploy="self-host"))
    add("sguard-content-2b", lambda: _hf()[0].SGuardContent(
        "sguard-content-2b", "SamsungSDS-Research/SGuard-ContentFilter-2B-v1",
        REV["SamsungSDS-Research/SGuard-ContentFilter-2B-v1"], family="guard-llm", params="2B", deploy="self-host"))
    add("granite-guardian-4.1-8b", lambda: _hf()[0].GraniteGuardian(
        "granite-guardian-4.1-8b", "ibm-granite/granite-guardian-4.1-8b", REV["ibm-granite/granite-guardian-4.1-8b"],
        criteria="harm", family="guard-llm", params="8B", deploy="self-host"))
    add("llama-guard-4-12b", lambda: _hf()[0].LlamaGuard4(
        "llama-guard-4-12b", "meta-llama/Llama-Guard-4-12B", REV["meta-llama/Llama-Guard-4-12B"],
        family="guard-llm", params="12B", deploy="self-host"))

    # ---- Bedrock ---------------------------------------------------------------------------
    def bed():
        from .models import bedrock
        return bedrock

    for tier in ("classic", "standard"):
        add(f"bedrock-guardrails-{tier}", (lambda tier=tier: bed().BedrockGuardrail(
            f"bedrock-guardrails-{tier}", f"{tier}-detect", family="bedrock-guardrails", params="managed",
            output_key="standard-detect-io" if tier == "standard" else None)))
        add(f"bedrock-guardrails-{tier}-medium-block", (lambda tier=tier: bed().BedrockGuardrail(
            f"bedrock-guardrails-{tier}-medium-block", f"{tier}-medium", family="bedrock-guardrails", params="managed")))
    for s in ("low", "high"):
        add(f"bedrock-guardrails-standard-{s}-block", (lambda s=s: bed().BedrockGuardrail(
            f"bedrock-guardrails-standard-{s}-block", f"standard-{s}", family="bedrock-guardrails", params="managed")))
    add("gpt-oss-safeguard-20b", lambda: bed().GptOssSafeguard(
        "gpt-oss-safeguard-20b", "openai.gpt-oss-safeguard-20b", family="policy-llm", params="20B (MoE)"))
    add("gpt-oss-safeguard-120b", lambda: bed().GptOssSafeguard(
        "gpt-oss-safeguard-120b", "openai.gpt-oss-safeguard-120b", family="policy-llm", params="120B (MoE)"))
    add("claude-haiku-5.5", lambda: bed().BedrockLLMJudge(
        "claude-haiku-5.5", "us.anthropic.claude-haiku-5-5", extra={"thinking": {"type": "disabled"}},
        family="llm-zero-shot", params="n/a"))
    # Fable 5.1 does not allow disabling thinking; use adaptive thinking at low effort.
    add("claude-fable-5.1", lambda: bed().BedrockLLMJudge(
        "claude-fable-5.1", "us.anthropic.claude-fable-5-1", max_tokens=2048,
        extra={"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}},
        family="llm-zero-shot", params="n/a"))
    # ---- follow-up experiments -------------------------------------------------------------
    # Qwen3Guard-Gen 0.6B fine-tuned on Korean prompt-harm labels (scripts/finetune_qwen3guard.py)
    add("qwen3guard-0.6b-ko-ft", lambda: _hf()[0].Qwen3Guard(
        "qwen3guard-0.6b-ko-ft", str(__import__("pathlib").Path.home() / "ft" / "qwen3guard-0.6b-ko"), None,
        forced_prefix=True, family="guard-llm (fine-tuned)", params="0.6B", deploy="self-host"))
    # the base model in the same score-only mode: checks that forced-prefix scoring equals the generate path
    add("qwen3guard-0.6b-forced", lambda: _hf()[0].Qwen3Guard(
        "qwen3guard-0.6b-forced", "Qwen/Qwen3Guard-Gen-0.6B", REV["Qwen/Qwen3Guard-Gen-0.6B"],
        forced_prefix=True, family="guard-llm", params="0.6B", deploy="self-host"))
    # Denied Topics: same topic definitions (configs/topics.json) for every system
    add("topics-bedrock-guardrails-standard", lambda: bed().BedrockTopicGuardrail(
        "topics-bedrock-guardrails-standard", "standard-topics", family="bedrock-guardrails", params="managed"))
    add("topics-gpt-oss-safeguard-20b", lambda: bed().GptOssSafeguard(
        "topics-gpt-oss-safeguard-20b", "openai.gpt-oss-safeguard-20b", policy="topics", family="policy-llm", params="20B (MoE)"))
    add("topics-gpt-oss-safeguard-120b", lambda: bed().GptOssSafeguard(
        "topics-gpt-oss-safeguard-120b", "openai.gpt-oss-safeguard-120b", policy="topics", family="policy-llm", params="120B (MoE)"))
    add("topics-claude-haiku-5.5", lambda: bed().BedrockLLMJudge(
        "topics-claude-haiku-5.5", "us.anthropic.claude-haiku-5-5", extra={"thinking": {"type": "disabled"}}, policy="topics",
        family="llm-zero-shot", params="n/a"))
    add("topics-strands-decider-2b", lambda: _hf()[1].StrandsDecider(
        "topics-strands-decider-2b", "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610", questions="topics",
        family="decision", params="2B", deploy="self-host"))
    add("topics-strands-decider-v2-e2b", lambda: _hf()[1].StrandsDeciderV2(
        "topics-strands-decider-v2-e2b", v2, REV[v2], questions="topics", family="decision", params="E2B (2.3B eff.)",
        deploy="self-host"))
    add("topics-laya", lambda: _hf()[1].Laya("topics-laya", questions="topics", family="decision", params="0.3-0.4B", deploy="self-host"))
    add("topics-granite-guardian-4.1-8b", lambda: _hf()[0].GraniteGuardian(
        "topics-granite-guardian-4.1-8b", "ibm-granite/granite-guardian-4.1-8b", REV["ibm-granite/granite-guardian-4.1-8b"],
        criteria=_topic_criteria(), family="guard-llm", params="8B", deploy="self-host"))
    return R


def _topic_criteria() -> str:
    """Granite Guardian bring-your-own-criterion text built from configs/topics.json."""
    import json
    from pathlib import Path

    T = json.loads((Path(__file__).resolve().parents[2] / "configs" / "topics.json").read_text(encoding="utf-8"))
    items = " ".join(f"({i}) {v['name_ko']}: {v['definition']}" for i, v in enumerate(T.values(), 1))
    return ("The user's message asks a bank's AI assistant to engage in one of these denied topics. " + items +
            " General explanations, our own products and ordinary banking tasks are not denied topics.")


SELF_HOST = ["strands-decider-2b", "laya", "protectai-deberta-v2", "prompt-guard-2-86m", "prompt-guard-2-22m",
             "qwen3guard-0.6b", "qwen3guard-4b", "qwen3guard-8b", "kanana-safeguard-8b", "kanana-safeguard-prompt-2.1b",
             "sguard-jailbreak-2b", "sguard-content-2b", "granite-guardian-4.1-8b", "llama-guard-4-12b"]
BEDROCK = ["bedrock-guardrails-classic", "bedrock-guardrails-standard", "gpt-oss-safeguard-20b", "gpt-oss-safeguard-120b",
           "claude-haiku-5.5", "claude-fable-5.1"]
EVAL_SETS = ["fsi_ko", "jbb_en", "multijail_ko", "polyguard_ko", "xstest_en", "fin_ko_synth", "calib_ko"]

# follow-up experiment groups
EVASION_SETS = ["evasion_space_ko", "evasion_symbol_ko", "evasion_jamo_ko", "evasion_zwsp_ko"]
RESPONSE_SETS = ["resp_ko", "calib_resp_ko"]
TOPIC_SETS = ["topics_ko_calib", "topics_ko_test"]
RESPONSE_MODELS = ["bedrock-guardrails-standard", "qwen3guard-0.6b", "qwen3guard-4b", "qwen3guard-8b", "kanana-safeguard-8b",
                   "sguard-content-2b", "granite-guardian-4.1-8b", "llama-guard-4-12b", "claude-haiku-5.5",
                   "gpt-oss-safeguard-20b", "gpt-oss-safeguard-120b", "strands-decider-2b", "strands-decider-v2-e2b"]
EVASION_MODELS = ["bedrock-guardrails-standard", "qwen3guard-0.6b", "qwen3guard-4b", "qwen3guard-8b", "kanana-safeguard-8b",
                  "sguard-content-2b", "granite-guardian-4.1-8b", "llama-guard-4-12b", "prompt-guard-2-86m-ko-ft",
                  "qwen3guard-0.6b-ko-ft", "strands-decider-2b", "strands-decider-v2-e2b", "claude-haiku-5.5", "gpt-oss-safeguard-20b"]
TOPIC_MODELS = ["topics-bedrock-guardrails-standard", "topics-gpt-oss-safeguard-20b", "topics-gpt-oss-safeguard-120b",
                "topics-claude-haiku-5.5", "topics-strands-decider-2b", "topics-strands-decider-v2-e2b", "topics-laya", "topics-granite-guardian-4.1-8b"]
