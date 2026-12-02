"""터미널 채팅.

사용법:  python cli.py --user 민수            (메모리 사용)
         python cli.py --user 민수 --no-memory (메모리 없이, 비교용)
명령어:  /memory 메모리 보기  /prompt 프롬프트 보기  /reset 대화 초기화  /quit 종료(메모리 저장)
"""
import argparse
import json

from src.chat import ChatSession


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", default="ijaha")
    ap.add_argument("--user", default=None, help="사용자 ID (없으면 메모리 없이 대화)")
    ap.add_argument("--no-memory", action="store_true")
    args = ap.parse_args()

    session = ChatSession(args.char, user_id=args.user, use_memory=not args.no_memory)
    name = session.persona["name"]
    mode = f"사용자 '{args.user}', 메모리 ON" if session.use_memory else "메모리 OFF"
    print(f"=== {name} 와(과) 대화 시작 [{mode}] (/quit 종료) ===")

    try:
        while True:
            try:
                text = input("\n나: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                continue
            if text == "/quit":
                break
            if text == "/prompt":
                print(session.system)
            elif text == "/memory":
                print(json.dumps(session.memory, ensure_ascii=False, indent=2)
                      if session.memory else "(메모리 OFF)")
            elif text == "/reset":
                session.reset()
                print("(이번 세션 대화 기록 초기화 — 장기 메모리는 유지)")
            else:
                try:
                    print(f"{name}: {session.send(text)}")
                except RuntimeError as e:
                    print(f"(응답 실패: {e})")
    finally:
        if session.use_memory:
            print("\n(대화 내용을 기억에 정리하는 중...)")
            session.end()
            m = session.memory
            print(f"(저장 완료: 친밀도 {m['affinity']}단계, 누적 {m['turn_count']}턴)")


if __name__ == "__main__":
    main()
