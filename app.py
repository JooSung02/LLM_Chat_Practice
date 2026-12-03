"""Streamlit 데모: 사용자별 메모리를 가진 캐릭터 챗봇.

실행: streamlit run app.py
- 왼쪽: 채팅 / 오른쪽: 현재 사용자 층(기억·친밀도)과 시스템 프롬프트
- 장기 메모리는 6턴마다, 또는 "대화 종료·저장" 시 갱신 (창만 닫으면 마지막 미반영 대화는 저장 안 됨)
"""
import streamlit as st

from src.chat import ChatSession
from src.memory import STAGE_MIN_TURNS, USER_DIR

CHAR = "ijaha"
NEW_USER = "(새 사용자)"

st.set_page_config(page_title="이자하 캐릭터 챗봇", layout="wide")


def existing_users() -> list[str]:
    d = USER_DIR / CHAR
    return sorted(p.stem for p in d.glob("*.json")) if d.exists() else []


# ---------------- 사이드바: 사용자·모드 선택 ----------------
with st.sidebar:
    st.header("사용자")
    choice = st.selectbox("사용자 선택", [NEW_USER] + existing_users())
    user_id = st.text_input("새 사용자 ID").strip() if choice == NEW_USER else choice
    use_memory = st.toggle("메모리 사용", value=True,
                           help="끄면 고정 층(설정 시트)만 사용. 평가의 조건 A와 같음")

    st.divider()
    with st.expander("기억 삭제"):
        if user_id and (USER_DIR / CHAR / f"{user_id}.json").exists():
            sure = st.checkbox(f"'{user_id}'의 기억 파일 삭제 (복구 불가)")
            if st.button("삭제", disabled=not sure):
                st.session_state.pop("session", None)  # 이전 세션이 종료 시 다시 저장하지 않게 먼저 폐기
                st.session_state.pop("key", None)
                (USER_DIR / CHAR / f"{user_id}.json").unlink()
                st.rerun()
        else:
            st.caption("저장된 기억 없음")

st.title("이자하 캐릭터 챗봇")
st.caption("웹툰 「광마회귀」 이자하 (20화 시점) · 비상업적 학습용 팬 프로젝트")

if not user_id:
    st.info("왼쪽에서 사용자를 고르거나 새 사용자 ID를 입력")
    st.stop()

# ---------------- 세션 관리 ----------------
# 사용자·모드가 바뀌면 이전 세션의 대화를 기억에 반영한 뒤 새 세션 시작
key = (user_id, use_memory)
if st.session_state.get("key") != key:
    old = st.session_state.get("session")
    if old:
        old.end()
    try:
        st.session_state.session = ChatSession(CHAR, user_id=user_id, use_memory=use_memory)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    st.session_state.key = key
s: ChatSession = st.session_state.session

col_chat, col_mem = st.columns([3, 2], gap="large")

# ---------------- 채팅 ----------------
with col_chat:
    box = st.container(height=560)
    with box:
        for m in s.history:
            st.chat_message("user" if m["role"] == "user" else "assistant").write(m["text"])

    if text := st.chat_input("이자하에게 말 걸기"):
        with box:
            st.chat_message("user").write(text)
            with st.spinner("이자하가 생각하는 중..."):
                try:
                    reply = s.send(text)
                except RuntimeError as e:
                    reply = None
                    st.error(f"응답 실패: {e}")
            if reply is not None:
                st.chat_message("assistant").write(reply)
                st.rerun()  # 오른쪽 기억 패널 갱신

# ---------------- 사용자 층 패널 ----------------
with col_mem:
    st.subheader("사용자 층 (기억)")
    if not s.use_memory:
        st.caption("메모리 OFF: 설정 시트(고정 층)만으로 대화. 사용자를 기억하지 않음")
    else:
        m = s.memory
        stage = s.persona["relationship_stages"][m["affinity"]]
        st.metric("친밀도", f"{m['affinity']}단계 · {stage['label']}")
        st.progress(m["affinity"] / 4)
        st.caption(f"지침: {stage['guide']}")
        nxt = m["affinity"] + 1
        if nxt in STAGE_MIN_TURNS:
            st.caption(f"다음 단계 조건: 누적 {STAGE_MIN_TURNS[nxt]}턴 이상 + 관계 진전 판단")

        st.markdown(f"**이름** {m['user_name'] or '-'} · **호칭** {m['nickname'] or '-'}  \n"
                    f"**누적** {m['turn_count']}턴 · **방문** {m['sessions']}회 · "
                    f"**미반영 대화** {len(s.pending) // 2}턴")
        st.markdown("**요약**")
        st.write(m["summary"] or "(아직 없음)")
        st.markdown("**아는 것**")
        st.markdown("\n".join(f"- {f}" for f in m["facts"]) or "(아직 없음)")

        with st.expander("친밀도 판단 기록"):
            for log in reversed(m["log"]):
                st.markdown(f"`{log['at']}` {log['stage']} (제안 {log['delta']:+d})  \n{log['reason']}")
            if not m["log"]:
                st.caption("기록 없음")

        c1, c2 = st.columns(2)
        if c1.button("지금 기억 정리", use_container_width=True, disabled=not s.pending):
            with st.spinner("기억 정리 중..."):
                s.flush()
            st.rerun()
        if c2.button("대화 종료·저장", use_container_width=True):
            with st.spinner("기억 정리 중..."):
                s.end()
            st.session_state.pop("session", None)  # 종료된 세션 폐기 → 다음 실행 때 새 세션
            st.session_state.pop("key", None)
            st.rerun()

    with st.expander("시스템 프롬프트 보기"):
        st.code(s.system, language=None, wrap_lines=True)
