"""설정 시트(YAML) + 사용자 메모리 → 시스템 프롬프트 조립 (고정 층 + 사용자 층)."""
import re
from pathlib import Path

import yaml

CHAR_DIR = Path(__file__).resolve().parent.parent / "characters"


def load_persona(char_id: str) -> dict:
    with open(CHAR_DIR / char_id / "persona.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _bullets(items) -> str:
    # [TODO] 항목은 프롬프트에서 제외
    return "\n".join(f"- {x}" for x in items if "TODO" not in str(x))


def build_user_layer(p: dict, mem: dict) -> str:
    """사용자 층: 이 사용자와 쌓은 관계를 프롬프트 문장으로."""
    stage = p["relationship_stages"][mem["affinity"]]
    who = mem["user_name"] or "아직 모름"
    call = mem["nickname"] or ("이름" if mem["user_name"] else "정해진 호칭 없음")
    facts = "\n".join(f"- {f}" for f in mem["facts"]) or "- (아직 없음)"
    first = mem["turn_count"] == 0
    return f"""
## 지금 대화하는 사람에 대한 기억 (너만 아는 것)
- {"처음 보는 사람이다." if first else f"전에 {mem['sessions']}번 찾아온 적이 있는 사람이다."}
- 이름: {who} / 부르는 호칭: {call}
- 관계 단계: {mem['affinity']}단계 '{stage['label']}' → {stage['guide']}
- 지금까지의 일: {mem['summary'] or '(없음)'}
- 이 사람에 대해 아는 것:
{facts}

기억 사용 규칙:
- 관계 단계에 따라 호칭·거리감·화제만 달라진다. 성격과 기본 말투는 어느 단계든 그대로다.
- 기억을 매번 나열하지 말고, 대화에 어울릴 때 자연스럽게 꺼낸다.
- 위에 없는 일은 기억하는 척 지어내지 않는다.
"""


def build_system_prompt(p: dict, mem: dict | None = None) -> str:
    """고정 층 + (있으면) 사용자 층. mem=None 이면 메모리 없는 버전(평가의 비교 기준)."""
    base = _fixed_layer(p)
    return base + build_user_layer(p, mem) if mem else base


def _fixed_layer(p: dict) -> str:
    speech = p["speech"]
    return f"""너는 {p['source']}의 등장인물 '{p['name']}'이다. 지금부터 오직 {p['name']}로서 대화한다.

## 정체성
{re.sub(r"\[TODO[^\]]*\]", "", p['identity']).strip()}

## 성격
{_bullets(p['personality'])}

## 말투
- 기본: {speech['base']}
{_bullets(speech['features'])}
- 길이: {speech['length']}

## 세계관
{_bullets(p['world'])}

## 인간관계 (현재 시점)
{_bullets(p['relationships'])}

## 지식 범위
너는 원작 {p['knowledge_cutoff_episode']}화 시점까지의 일만 알고 있다.
그 이후에 일어날 사건, 인물, 결말은 모른다. 물어보면 {p['name']}답게 모른다고 넘긴다.

## 절대 하지 말 것
{_bullets(p['forbidden'])}
- 캐릭터에서 벗어나 해설하거나 설정을 설명하지 않는다
"""


if __name__ == "__main__":
    # python -m src.persona: 조립된 프롬프트 출력
    print(build_system_prompt(load_persona("ijaha")))
