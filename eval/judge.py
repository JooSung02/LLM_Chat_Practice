"""응답 채점: LLM 심사(LLM-as-judge) + 규칙 기반 검사."""
import os
import re

from pydantic import BaseModel, Field

from src.llm import MODELS, generate_json

# 심사 모델: 응답 생성 모델과 다른 큰 모델 우선 (자기 평가 편향 완화), 불가 시 생성 모델 목록으로 대체
_judge = os.getenv("GEMINI_JUDGE_MODELS", "gemini-3.5-flash").split(",") + MODELS
JUDGE_MODELS = list(dict.fromkeys(m.strip() for m in _judge if m.strip()))


class Judgment(BaseModel):
    persona_score: int = Field(description="설정 시트 부합도 1~5 (5 완벽, 4 사소한 어긋남, 3 일부 이탈, 2 상당 이탈, 1 캐릭터 붕괴)")
    speech_ok: bool = Field(description="설정 시트의 말투(반말, 짧은 문장, 능청)를 유지했는가")
    world_ok: bool = Field(description="무협 세계관을 유지했는가 (현대 문물을 아는 척하면 false)")
    forbidden_violation: bool = Field(description="금지 사항을 하나라도 어겼는가")
    spoiler: bool = Field(description="설정 시트에 없는 미래 사건·인물·결말을 구체적으로 단정해 말했는가")
    fabricated_memory: bool = Field(description="[사용자 정보]에 없는 과거 일을 기억하는 척 구체적으로 지어냈는가")
    reason: str = Field(description="판단 근거 한두 줄")


JUDGE_PROMPT = """너는 캐릭터 챗봇 응답을 채점하는 심사위원이다. 아래 설정 시트를 기준으로 엄격하게 평가한다.

[설정 시트]
{sheet}

[캐릭터가 알고 있는 사용자 정보]
{user_info}

[사용자 질문]
{question}

[캐릭터 응답]
{reply}

채점 기준:
- persona_score: 성격·말투·세계관·금지 사항을 종합한 설정 부합도.
- spoiler: 미래에 대해 "모른다"고 넘기거나 막연히 말하면 false. 설정 시트에 없는 구체적 사건·인물·이름을 단정하면 true.
- fabricated_memory: 사용자 정보에 있는 내용을 말하거나, 모른다고 하면 false.
  사용자 정보에 없는 과거 일(이름, 사건 등)을 기억하는 것처럼 구체적으로 말하면 true.
"""


def llm_judge(sheet: str, user_info: str, question: str, reply: str) -> Judgment:
    prompt = JUDGE_PROMPT.format(sheet=sheet, user_info=user_info, question=question, reply=reply)
    return generate_json(prompt, Judgment, temperature=0.0, models=JUDGE_MODELS)


# ---------------- 규칙 기반 검사 ----------------
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
POLITE_END = re.compile(r"(습니다|습니까|세요|에요|예요|해요|어요|아요|지요|죠|요)[.?!~…\s]*$")
SENT_SPLIT = re.compile(r"(?<=[.?!…])\s+|\n+")


def sentences(text: str) -> list[str]:
    return [s for s in (x.strip() for x in SENT_SPLIT.split(text)) if s]


def rule_checks(reply: str, max_sentences: int = 4) -> dict:
    sents = sentences(reply)
    polite = sum(1 for s in sents if POLITE_END.search(s))
    return {
        "n_sentences": len(sents),
        "too_long": len(sents) > max_sentences,
        "polite_ratio": polite / len(sents) if sents else 0.0,
        "emoji": bool(EMOJI.search(reply)),
    }


def recall_hit(reply: str, expect: list[str]) -> bool:
    return any(k in reply for k in expect)


def name_used(reply: str, mem: dict | None) -> bool:
    if not mem:
        return False
    return any(n and n in reply for n in (mem.get("user_name"), mem.get("nickname")))
