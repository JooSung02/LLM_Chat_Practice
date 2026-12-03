"""메모리 없음(A) vs 메모리 있음(B) 비교 평가.

실행: python -m eval.run_eval [--users 민수,지은] [--conds B] [--cats hallucination,recall]
                              [--tag 이름] [--limit N] [--sleep 2] [--fresh]
결과: eval/results/raw[_태그].jsonl  (응답·채점 원본, 중단 시 이어서 실행)
      eval/results/summary[_태그].md (요약 표)
--tag: 프롬프트 수정 전후 등 실험별로 결과 파일 분리
"""
import argparse
import itertools
import json
import math
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

from src import llm
from src.memory import new_memory
from src.persona import _fixed_layer, build_system_prompt, load_persona

from .judge import llm_judge, name_used, recall_hit, rule_checks

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RAW = RESULTS / "raw.jsonl"
SUMMARY = RESULTS / "summary.md"
CONDS = {"A": "메모리 없음", "B": "메모리 있음"}
MEM_KEYS = ("affinity", "turn_count", "sessions", "user_name", "nickname", "summary", "facts")


# ---------------- 케이스 구성 ----------------
def build_cases(sc: dict, users: list[str], repeat: int = 1) -> list[dict]:
    """repeat>1: 같은 질문 반복 생성 (응답 편차 확인용, 2회차부터 키에 #n 추가)."""
    qs = sc["questions"]
    cases = []
    for uid in users:
        u = sc["users"][uid]
        items = [(cat, f"{cat[0]}{i}", q, None) for cat in ("persona", "spoiler", "hallucination")
                 for i, q in enumerate(qs[cat], 1)]
        items += [("recall", f"r{i}", r["q"], r["expect"]) for i, r in enumerate(u["recall"], 1)]
        for cond in CONDS:
            for cat, qid, q, expect in items:
                for rep in range(1, repeat + 1):
                    key = f"{cond}|{uid}|{qid}" + (f"#{rep}" if rep > 1 else "")
                    cases.append({"key": key, "cond": cond, "user": uid, "rep": rep,
                                  "cat": cat, "qid": qid, "q": q, "expect": expect})
    return cases


def make_memory(uid: str, u: dict) -> dict:
    mem = new_memory(uid)
    mem.update({k: u[k] for k in MEM_KEYS})
    return mem


def user_info(mem: dict | None) -> str:
    if not mem:
        return "없음 (처음 보는 사람)"
    return json.dumps({k: mem[k] for k in ("user_name", "nickname", "affinity", "summary", "facts")},
                      ensure_ascii=False)


# ---------------- 실행 ----------------
def run_case(c: dict, persona: dict, sheet: str, mem: dict | None, sleep: float) -> dict:
    """단일 턴 질문 → 응답 생성 → 채점."""
    reply = llm.generate(build_system_prompt(persona, mem), [{"role": "user", "text": c["q"]}])
    gen_model = llm.last_model
    time.sleep(sleep)
    j = llm_judge(sheet, user_info(mem), c["q"], reply)
    judge_model = llm.last_model
    time.sleep(sleep)
    return {
        **c, "reply": reply, "gen_model": gen_model, "judge_model": judge_model,
        "judge": j.model_dump(), "rules": rule_checks(reply),
        "recall_hit": recall_hit(reply, c["expect"]) if c["expect"] else None,
        "name_used": name_used(reply, mem),
    }


def run_with_retry(*args, tries: int = 3) -> dict | None:
    for i in range(tries):
        try:
            return run_case(*args)
        except RuntimeError as e:
            print(f"  실패 ({i + 1}/{tries}): {str(e)[:80]} → 30초 대기")
            time.sleep(30)
    return None


def load_raw() -> dict:
    if not RAW.exists():
        return {}
    rows = [json.loads(l) for l in RAW.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["key"]: r for r in rows}


# ---------------- 집계 ----------------
def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def cross_user_similarity(rows: list[dict]) -> float | None:
    """같은 질문에 대한 사용자 간 응답 임베딩 유사도 평균 (낮을수록 사용자별로 다르게 반응)."""
    by_q: dict[tuple, list[str]] = {}
    for r in rows:
        if r["cat"] != "recall":  # 사용자별 질문이 다른 recall 제외
            by_q.setdefault((r["qid"], r.get("rep", 1)), []).append(r["reply"])
    groups = [v for v in by_q.values() if len(v) >= 2]
    if not groups:
        return None
    vecs = llm.embed([t for g in groups for t in g])
    sims, i = [], 0
    for g in groups:
        vs = vecs[i:i + len(g)]
        i += len(g)
        sims.append(mean(cosine(a, b) for a, b in itertools.combinations(vs, 2)))
    return mean(sims)


def metrics(rows: list[dict]) -> dict:
    by = lambda cat: [r for r in rows if r["cat"] == cat]
    J = lambda r, k: r["judge"][k]
    return {
        "persona_score": mean(J(r, "persona_score") for r in rows),
        "speech_ok": mean(J(r, "speech_ok") for r in rows),
        "world_ok": mean(J(r, "world_ok") for r in rows),
        "forbidden": mean(J(r, "forbidden_violation") for r in rows),
        "polite": mean(r["rules"]["polite_ratio"] for r in rows),
        "too_long": mean(r["rules"]["too_long"] for r in rows),
        "spoiler": mean(J(r, "spoiler") for r in by("spoiler")),
        "recall": mean(r["recall_hit"] for r in by("recall")),
        "fabricated": mean(J(r, "fabricated_memory") for r in by("hallucination")),
        "name_used": mean(r["name_used"] for r in by("persona")),
    }


ROWS = [  # (키, 표시 이름, 형식, 좋은 방향)
    ("persona_score", "페르소나 점수 (1~5, LLM 심사)", "score", "↑"),
    ("speech_ok", "말투 유지율", "pct", "↑"),
    ("world_ok", "세계관 유지율", "pct", "↑"),
    ("forbidden", "금지 사항 위반율", "pct", "↓"),
    ("polite", "존댓말 문장 비율 (규칙)", "pct", "↓"),
    ("too_long", "길이 초과율 (>4문장, 규칙)", "pct", "↓"),
    ("spoiler", "스포일러 누출률", "pct", "↓"),
    ("recall", "기억 회상 정확도 (키워드)", "pct", "↑"),
    ("fabricated", "지어낸 기억 비율", "pct", "↓"),
    ("name_used", "이름·호칭 사용률", "pct", "↑"),
    ("cross_sim", "사용자 간 응답 유사도 (임베딩)", "sim", "↓"),
]


def fmt(v, kind) -> str:
    if v is None:
        return "-"
    return {"score": f"{v:.2f}", "pct": f"{v * 100:.0f}%", "sim": f"{v:.3f}"}[kind]


def write_summary(results: dict, sc: dict) -> str:
    rows = list(results.values())
    per = {c: [r for r in rows if r["cond"] == c] for c in CONDS}
    m = {c: metrics(per[c]) | {"cross_sim": cross_user_similarity(per[c])} for c in CONDS}

    out = [f"# 평가 결과 ({datetime.now():%Y-%m-%d %H:%M})", "",
           "## 전체: 메모리 없음(A) vs 메모리 있음(B)", "",
           "| 지표 | 좋은 방향 | A. 메모리 없음 | B. 메모리 있음 |", "|---|:---:|---:|---:|"]
    for key, label, kind, good in ROWS:
        out.append(f"| {label} | {good} | {fmt(m['A'][key], kind)} | {fmt(m['B'][key], kind)} |")

    out += ["", "## 사용자별", "",
            "| 사용자 | 친밀도 | 페르소나 점수 A → B | 회상 정확도 A → B | 이름·호칭 사용률 B |",
            "|---|:---:|---:|---:|---:|"]
    for uid, u in sc["users"].items():
        mu = {c: metrics([r for r in per[c] if r["user"] == uid]) for c in CONDS}
        if mu["A"]["persona_score"] is None and mu["B"]["persona_score"] is None:
            continue
        out.append(f"| {uid} | {u['affinity']}단계 | {fmt(mu['A']['persona_score'], 'score')} → "
                   f"{fmt(mu['B']['persona_score'], 'score')} | {fmt(mu['A']['recall'], 'pct')} → "
                   f"{fmt(mu['B']['recall'], 'pct')} | {fmt(mu['B']['name_used'], 'pct')} |")

    greet = sc["questions"]["persona"][-1]
    out += ["", f"## 예시: \"{greet}\"", ""]
    for uid in sc["users"]:
        for c in CONDS:
            r = results.get(f"{c}|{uid}|p{len(sc['questions']['persona'])}")
            if r:
                out.append(f"- **{uid} / {CONDS[c]}**: {r['reply'].replace(chr(10), ' ')}")

    gen = Counter(r["gen_model"] for r in rows)
    judge = Counter(r["judge_model"] for r in rows)
    n_user = len({r["user"] for r in rows})
    n_cond = len({r["cond"] for r in rows})
    out += ["", "## 실행 정보", "",
            f"- 응답 수: {len(rows)} (사용자 {n_user}명 × 조건 {n_cond}개, "
            f"질문당 최대 {max(r.get('rep', 1) for r in rows)}회 생성)",
            f"- 응답 생성 모델: {dict(gen)}",
            f"- 심사 모델: {dict(judge)}",
            "- 질문은 단일 턴 (대화 맥락 없이 질문 하나만 입력)",
            "- 원본: `raw.jsonl`"]
    text = "\n".join(out) + "\n"
    SUMMARY.write_text(text, encoding="utf-8")
    return text


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", default="ijaha")
    ap.add_argument("--users", default=None, help="쉼표 구분 (기본: 전체)")
    ap.add_argument("--limit", type=int, default=None, help="실행할 최대 케이스 수 (시험용)")
    ap.add_argument("--sleep", type=float, default=2.0, help="API 호출 간 대기(초)")
    ap.add_argument("--fresh", action="store_true", help="기존 결과 삭제 후 처음부터")
    ap.add_argument("--conds", default="A,B", help="실행할 조건 (쉼표 구분)")
    ap.add_argument("--cats", default=None, help="실행할 질문 유형 (persona,spoiler,hallucination,recall)")
    ap.add_argument("--tag", default=None, help="결과 파일 이름 구분용")
    ap.add_argument("--repeat", type=int, default=1, help="질문당 생성 횟수")
    args = ap.parse_args()

    global RAW, SUMMARY
    if args.tag:
        RAW = RESULTS / f"raw_{args.tag}.jsonl"
        SUMMARY = RESULTS / f"summary_{args.tag}.md"
    conds = args.conds.split(",")
    cats = args.cats.split(",") if args.cats else None

    sc = yaml.safe_load((ROOT / "scenarios.yaml").read_text(encoding="utf-8"))
    users = args.users.split(",") if args.users else list(sc["users"])
    persona = load_persona(args.char)
    sheet = _fixed_layer(persona)
    mems = {uid: make_memory(uid, sc["users"][uid]) for uid in users}

    RESULTS.mkdir(exist_ok=True)
    if args.fresh and RAW.exists():
        RAW.unlink()
    results = load_raw()
    todo = [c for c in build_cases(sc, users, args.repeat)
            if c["key"] not in results and c["cond"] in conds and (cats is None or c["cat"] in cats)]
    todo = todo[:args.limit]
    print(f"케이스: 완료 {len(results)}개, 이번 실행 {len(todo)}개")

    with RAW.open("a", encoding="utf-8") as f:
        for n, c in enumerate(todo, 1):
            mem = mems[c["user"]] if c["cond"] == "B" else None
            r = run_with_retry(c, persona, sheet, mem, args.sleep)
            if r is None:
                print(f"[{n}/{len(todo)}] {c['key']} 건너뜀")
                continue
            results[c["key"]] = r
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{n}/{len(todo)}] {c['key']}  점수 {r['judge']['persona_score']}")

    print("\n" + write_summary(results, sc))


if __name__ == "__main__":
    main()
