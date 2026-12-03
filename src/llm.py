"""Gemini 호출 래퍼.

모델 이름, 재시도 등 API 의존 부분을 이 모듈로 한정 (다른 LLM으로 교체 시 이 파일만 수정).
"""
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
# 주 모델 과부하(503)·한도 초과(429) 시 순서대로 시도할 예비 모델
FALLBACKS = [m.strip() for m in os.getenv(
    "GEMINI_FALLBACK_MODELS", "gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",") if m.strip()]
MODELS = [MODEL] + [m for m in FALLBACKS if m != MODEL]
last_model: str | None = None  # 마지막으로 응답한 모델 (평가 기록용)

_client = None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError(".env에 GEMINI_API_KEY 미설정 (.env.example 참고)")
        _client = genai.Client(api_key=key)
    return _client


def generate(system: str, history: list[dict], temperature: float = 0.8) -> str:
    """history: [{"role": "user"|"model", "text": "..."}, ...]  (마지막은 user)

    대화 기록은 SDK chat 객체 대신 리스트로 직접 관리 (입력 내용 확인·요약·잘라내기 제어 목적).
    """
    contents = [
        types.Content(role=m["role"], parts=[types.Part(text=m["text"])])
        for m in history
    ]
    config = types.GenerateContentConfig(system_instruction=system, temperature=temperature)
    resp = _call(contents, config)
    return (resp.text or "").strip()


def generate_json(prompt: str, schema, temperature: float = 0.2, models: list[str] | None = None):
    """구조화 출력(pydantic 스키마)으로 응답 형식 강제. 메모리 갱신·평가 채점용.

    낮은 temperature: 요약·채점은 일관성 우선.
    models: 기본 모델 목록 대신 사용할 모델 순서 (평가 심사 모델 분리용)
    """
    config = types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type="application/json",
        response_schema=schema,
    )
    resp = _call(prompt, config, models)
    if resp.parsed is None:  # 형식이 깨진 응답
        raise RuntimeError("JSON 응답 파싱 실패")
    return resp.parsed  # schema 타입 객체


EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
COOLDOWN_SEC = 120  # 429 받은 모델을 건너뛰는 시간
_cooldown: dict[str, float] = {}


def embed(texts: list[str]) -> list[list[float]]:
    """문장 임베딩 (응답 간 유사도 계산용).

    무료 등급 한도: 분당 100문장 (요청 1건이 아니라 문장 수 기준) → 429 시 1분 대기 후 재시도.
    """
    for attempt in range(4):
        try:
            resp = get_client().models.embed_content(model=EMBED_MODEL, contents=texts)
            return [e.values for e in resp.embeddings]
        except errors.APIError as e:
            if e.code != 429 or attempt == 3:
                raise
            print("  (임베딩 분당 한도 초과, 60초 대기)")
            time.sleep(60)


def _call(contents, config, models: list[str] | None = None):
    """주 모델 → 예비 모델 순서로 호출.

    - 500/503(서버 과부하): 같은 모델 1회 재시도 후 다음 모델
    - 429(한도 초과)·404(사용 불가) 등: 즉시 다음 모델
    """
    global last_model
    models = models or MODELS
    last_error = None
    for model in models:
        if time.time() < _cooldown.get(model, 0):
            continue  # 최근 한도 초과 모델은 잠시 건너뜀
        for attempt in range(2):
            try:
                resp = get_client().models.generate_content(model=model, contents=contents, config=config)
                if model != models[0] and model != last_model:
                    print(f"  ({models[0]} 응답 불가 → 예비 모델 {model} 사용)")
                last_model = model
                return resp
            except errors.APIError as e:
                last_error = e
                if e.code in (500, 503) and attempt == 0:
                    time.sleep(3)
                    continue
                if e.code == 429:
                    _cooldown[model] = time.time() + COOLDOWN_SEC
                break  # 다음 모델
    if last_error is None:  # 전부 쿨다운 중
        raise RuntimeError(f"모든 모델이 한도 초과 대기 중 ({', '.join(models)})")
    raise RuntimeError(
        f"모든 모델 호출 실패 ({', '.join(models)}), 마지막 오류: {last_error.code}. "
        "잠시 후 재시도하거나 `python -m src.llm`으로 사용 가능 모델 확인 후 .env 수정"
    ) from last_error


if __name__ == "__main__":
    # python -m src.llm: flash 계열 모델별 실제 호출 가능 여부 확인
    # (목록에 있어도 신규 사용자에게 막힌 모델이 있어 직접 호출로 확인)
    skip = ("image", "embedding", "banana", "omni")
    for m in get_client().models.list():
        name = m.name.removeprefix("models/")
        if "flash" not in name or any(s in name for s in skip):
            continue
        try:
            get_client().models.generate_content(model=name, contents="hi")
            print(f"OK    {name}")
        except errors.APIError as e:
            print(f"FAIL  {name}  ({e.code})")
