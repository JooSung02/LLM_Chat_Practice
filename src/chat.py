"""대화 한 세션 = 시스템 프롬프트(고정 층 + 사용자 층) + 최근 대화 기록.

기억은 두 겹:
- 단기: 이번 세션의 최근 N턴 원문 (history)
- 장기: 사용자 메모리 JSON (요약·사실·친밀도). 세션이 끝나도 남음
"""
from .llm import generate
from .memory import load_memory, save_memory, update_memory
from .persona import build_system_prompt, load_persona


class ChatSession:
    def __init__(self, char_id: str, user_id: str | None = None, use_memory: bool = True,
                 max_turns: int = 10, update_every: int = 6):
        self.char_id = char_id
        self.persona = load_persona(char_id)
        self.use_memory = use_memory and user_id is not None
        self.memory = load_memory(char_id, user_id) if self.use_memory else None
        self.history: list[dict] = []
        # 장기 메모리에 미반영된 대화 (이전 세션의 정리 실패분 포함)
        self.pending: list[dict] = self.memory.get("pending", []) if self.use_memory else []
        self.max_turns = max_turns
        self.update_every = update_every  # 메모리 갱신 주기(턴)

    @property
    def system(self) -> str:
        # 메모리 변경 반영을 위해 매 턴 재조립
        return build_system_prompt(self.persona, self.memory)

    def send(self, user_text: str) -> str:
        self.history.append({"role": "user", "text": user_text})
        recent = self.history[-self.max_turns * 2:]
        try:
            reply = generate(self.system, recent)
        except RuntimeError:
            self.history.pop()  # 응답 실패한 질문은 기록에서 제거
            raise
        self.history.append({"role": "model", "text": reply})

        if self.use_memory:
            self.memory["turn_count"] += 1
            self.pending += self.history[-2:]
            if len(self.pending) >= self.update_every * 2:
                self.flush()
        return reply

    def flush(self) -> None:
        """누적 대화를 요약해 장기 메모리에 반영 후 저장.

        요약 실패(API 오류) 시 원문을 "pending"에 보관 → 다음 세션에서 재시도.
        """
        if not (self.use_memory and self.pending):
            return
        try:
            self.memory = update_memory(self.memory, self.persona, self.pending)
            self.pending = []
        except RuntimeError as e:
            print(f"  (기억 정리 실패, 원문 보관 후 다음 세션에서 재시도: {e})")
        self.memory["pending"] = self.pending
        save_memory(self.char_id, self.memory)

    def end(self) -> None:
        """세션 종료: 남은 대화 반영 + 방문 횟수 기록."""
        if not self.use_memory:
            return
        had_talk = bool(self.history)  # 이번 세션 대화 여부
        self.flush()
        if had_talk:
            self.memory["sessions"] += 1
            save_memory(self.char_id, self.memory)
        self.history = []  # 중복 호출 시 방문 횟수 재증가 방지

    def reset(self) -> None:
        self.history.clear()
