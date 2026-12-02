"""사용자 층(User layer): 사용자별 관계 메모리.

저장 위치: data/users/{캐릭터}/{사용자}.json
갱신 방식: N턴마다 "기존 메모리 + 새 대화"를 LLM에 입력 → 갱신된 메모리를 JSON으로 수신.
"""
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from .llm import generate_json

USER_DIR = Path(__file__).resolve().parent.parent / "data" / "users"

MAX_FACTS = 15
# 친밀도 n단계 진입에 필요한 최소 누적 턴 수 (LLM 판단만으로 단계가 급상승하는 것 방지)
STAGE_MIN_TURNS = {2: 6, 3: 20, 4: 40}


def _path(char_id: str, user_id: str) -> Path:
    if not re.fullmatch(r"[\w가-힣-]{1,40}", user_id):
        raise ValueError("user_id는 한글/영문/숫자/_/- 만 사용 (최대 40자)")
    return USER_DIR / char_id / f"{user_id}.json"


def new_memory(user_id: str) -> dict:
    return {
        "user_id": user_id,
        "user_name": None,    # 사용자가 밝힌 이름
        "nickname": None,     # 캐릭터가 사용자를 부르는 호칭 (요청했거나 대화에서 생긴 것)
        "affinity": 1,        # 친밀도 단계 1~4
        "summary": "",        # 지금까지 관계·대화 요약
        "facts": [],          # 사용자에 대해 알게 된 사실들
        "turn_count": 0,      # 누적 대화 턴 수
        "sessions": 0,        # 대화를 시작한 횟수
        "log": [],            # 친밀도 판단 기록 (데모·디버깅용)
        "pending": [],        # 요약 실패로 미반영된 대화 원문
        "updated_at": None,
    }


def load_memory(char_id: str, user_id: str) -> dict:
    p = _path(char_id, user_id)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return new_memory(user_id)


def save_memory(char_id: str, mem: dict) -> None:
    p = _path(char_id, mem["user_id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    mem["updated_at"] = datetime.now().isoformat(timespec="seconds")
    p.write_text(json.dumps(mem, ensure_ascii=False, indent=2), encoding="utf-8")


class MemoryUpdate(BaseModel):
    """메모리 갱신 응답 스키마."""
    summary: str = Field(description="기존 요약과 새 대화를 합친 관계·대화 요약. 5문장 이내")
    facts: list[str] = Field(description="사용자에 대한 사실 목록(기존 것 포함, 중복·틀린 것 정리). 짧은 명사구")
    user_name: Optional[str] = Field(description="사용자가 밝힌 이름. 모르면 null")
    nickname: Optional[str] = Field(description="캐릭터가 사용자를 부르기로 한 호칭. 없으면 null")
    affinity_delta: int = Field(description="이번 대화로 관계가 가까워졌으면 1, 그대로면 0, 나빠졌으면 -1")
    reason: str = Field(description="affinity_delta를 그렇게 정한 이유 한 줄")


UPDATE_PROMPT = """너는 캐릭터 챗봇의 기억 관리자다. 캐릭터 '{name}'와 한 사용자의 관계 메모리를 갱신한다.

[기존 메모리]
{memory}

[새로 나눈 대화]
{convo}

규칙:
- 대화에 실제로 나온 내용만 기록한다. 추측해서 지어내지 않는다.
- facts에는 사용자에 대한 것만 (이름, 취향, 상황, 했던 약속 등). 캐릭터 자신의 설정은 넣지 않는다.
- 사용자가 정보를 정정하면 예전 사실을 고친다.
- affinity_delta: 평범한 인사·잡담만 했으면 0. 사용자가 마음을 열거나 즐거운 교류가 있었으면 1.
  무례하거나 캐릭터를 함부로 대했으면 -1.
"""


def update_memory(mem: dict, persona: dict, new_turns: list[dict]) -> dict:
    """mem 갱신 후 반환 (파일 저장은 호출 측)."""
    name = persona["name"]
    convo = "\n".join(
        f"{'사용자' if t['role'] == 'user' else name}: {t['text']}" for t in new_turns
    )
    view = {k: mem[k] for k in ("user_name", "nickname", "affinity", "summary", "facts")}
    upd: MemoryUpdate = generate_json(
        UPDATE_PROMPT.format(name=name, memory=json.dumps(view, ensure_ascii=False), convo=convo),
        MemoryUpdate,
    )

    mem["summary"] = upd.summary
    mem["facts"] = upd.facts[-MAX_FACTS:]
    mem["user_name"] = upd.user_name or mem["user_name"]   # null이 오면 기존 값 유지
    mem["nickname"] = upd.nickname or mem["nickname"]

    # 친밀도: LLM은 방향(+1/0/-1)만 제안, 단계 변경은 규칙으로 결정
    before = mem["affinity"]
    target = max(1, min(4, before + max(-1, min(1, upd.affinity_delta))))
    if target > before and mem["turn_count"] < STAGE_MIN_TURNS[target]:
        target = before  # 대화량 부족 → 보류
    mem["affinity"] = target
    mem["log"] = (mem["log"] + [{
        "at": datetime.now().isoformat(timespec="seconds"),
        "delta": upd.affinity_delta, "stage": f"{before}->{target}", "reason": upd.reason,
    }])[-10:]
    return mem
