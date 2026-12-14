import asyncio
import tempfile
from pathlib import Path
from typing import Any

import streamlit as st

from config import settings
from core.llm_client import create_llm_client
from core.orchestrator import MedhaOrchestrator
from models.execution_policy import get_execution_mode_profile
from utils.token_tracker import TokenTracker


PROVIDER_LABELS = {
    "groq": "Groq",
    "gemini": "Gemini",
    "groq_gemini": "Groq planning + Gemini execution",
}
MODE_LABELS = {"lite": "Lite", "balanced": "Balanced", "full": "Advanced"}


def configured_model(provider: str) -> str:
    if provider == "groq_gemini":
        return f"Groq: {settings.GROQ_MODEL} | Gemini: {settings.GEMINI_MODEL}"
    return {
        "groq": settings.GROQ_MODEL,
        "gemini": settings.GEMINI_MODEL,
    }[provider]


def provider_ready(provider: str) -> tuple[bool, str]:
    if provider == "groq_gemini":
        ready = bool(
            settings.GROQ_API_KEY
            and settings.GROQ_MODEL
            and settings.GEMINI_API_KEY
            and settings.GEMINI_MODEL
        )
        return ready, "Groq and Gemini API keys/models are both required"
    if provider == "groq":
        ready = bool(settings.GROQ_API_KEY and settings.GROQ_MODEL)
        return ready, "GROQ_API_KEY or GROQ_MODEL is missing"
    if provider == "gemini":
        ready = bool(settings.GEMINI_API_KEY and settings.GEMINI_MODEL)
        return ready, "GEMINI_API_KEY or GEMINI_MODEL is missing"
    raise ValueError(f"Unsupported UI provider: {provider}")


def create_pipeline_clients(provider: str) -> tuple[Any, Any]:
    tracker = TokenTracker(name=f"medha_ui_{provider}")
    if provider == "groq_gemini":
        planner_client = create_llm_client(provider="groq", token_tracker=tracker)
        execution_client = create_llm_client(provider="gemini", token_tracker=tracker)
        return planner_client, execution_client
    client = create_llm_client(provider=provider, token_tracker=tracker)
    return client, client


def run_project_task(
    task: str,
    provider: str,
    uploads: list[Any],
    source_urls: list[str],
    max_specialists: int | None = None,
    execution_mode: str | None = None,
) -> dict[str, Any]:
    planner_client, execution_client = create_pipeline_clients(provider)
    orchestrator_kwargs = {
        "llm_client": execution_client,
        "planner_client": planner_client if provider == "groq_gemini" else None,
        "storage_mode": "ephemeral",
    }
    if provider == "groq_gemini":
        execution_mode = execution_mode or settings.MEDHA_EXECUTION_MODE
        profile_limit = get_execution_mode_profile(execution_mode).max_specialists
        specialist_limit = min(
            max(1, int(settings.MAX_CONCURRENT_AGENTS)),
            profile_limit if profile_limit is not None else settings.MAX_CONCURRENT_AGENTS,
        )
        if max_specialists is None:
            max_specialists = min(3, specialist_limit)
        if not 1 <= max_specialists <= specialist_limit:
            raise ValueError("The requested specialist count exceeds the backend limit.")
        orchestrator_kwargs["max_concurrency"] = max_specialists
        orchestrator_kwargs["execution_mode"] = execution_mode
    orchestrator = MedhaOrchestrator(
        **orchestrator_kwargs,
    )

    with tempfile.TemporaryDirectory(prefix="medha-ui-") as temporary_root:
        document_paths = []
        for index, upload in enumerate(uploads):
            safe_name = Path(upload.name).name or f"document-{index}"
            document_path = Path(temporary_root) / f"{index}_{safe_name}"
            document_path.write_bytes(upload.getvalue())
            document_paths.append(str(document_path))

        run = (
            orchestrator._run_legacy_orchestrated_task
            if provider == "groq_gemini"
            else orchestrator.run_task
        )
        result = asyncio.run(
            run(
                user_input=task,
                documents=document_paths,
                source_urls=source_urls,
                storage_mode="ephemeral",
                allowed_document_root=temporary_root,
            )
        )
    result_data = result.model_dump(mode="json")
    result_data["provider"] = provider
    result_data["model"] = configured_model(provider)
    result_data["execution_kind"] = "multi_agent" if provider == "groq_gemini" else "single_pass"
    if provider == "groq_gemini":
        result_data["execution_mode"] = execution_mode
        provider_calls = result_data.get("provider_call_records") or []
        result_data["request_count"] = len(provider_calls)
        result_data["retry_count"] = sum(
            1 for call in provider_calls if (call.get("retry_number") or 0) > 0
        )
    return result_data


def render_run(result: dict[str, Any]) -> None:
    st.divider()
    st.markdown(f"### Execution `{result['execution_id']}`")
    status = result.get("status", "UNKNOWN")
    if status == "SUCCESS":
        mode = MODE_LABELS.get(result.get("execution_mode"), "Orchestrated")
        description = f"{mode} orchestration" if result.get("execution_kind") == "multi_agent" else "single-pass generation"
        st.success(f"{status} · {description}")
    elif status == "FAILED":
        st.error(f"{status} · {result.get('error') or 'The execution did not complete.'}")
    else:
        st.warning(f"{status} · Source retrieval or generation may have been incomplete.")

    st.caption(
        f"Provider: {result.get('provider', 'unavailable')} · "
        f"Model: {result.get('model') or 'unavailable'} · "
        f"Requests: {result.get('request_count', 'unavailable')} · "
        f"Retries: {result.get('retry_count', 'unavailable')}"
    )
    if result.get("execution_kind") == "multi_agent":
        st.caption(f"Specialists: {len(result.get('task_results') or [])}")
    if result.get("token_usage") is not None:
        st.caption(
            f"Tokens: {result['token_usage']:,} · "
            f"{result.get('token_usage_source', 'source unavailable')}"
        )
    st.markdown(result.get("final_answer") or "No final response was produced.")
    st.caption("The response was not independently verified.")

    provider_calls = result.get("provider_call_records", [])
    with st.expander(f"Provider requests · {len(provider_calls)}"):
        for call in provider_calls:
            st.write(
                f"{call.get('provider', 'Provider')} · {call.get('status', 'UNKNOWN')} · "
                f"attempt {call.get('attempt_number', '?')} · {call.get('stage', 'stage unavailable')}"
            )

    diagnostics = result.get("retrieval_diagnostics", [])
    if diagnostics:
        with st.expander("Source processing"):
            for diagnostic in diagnostics:
                st.write(diagnostic)

    st.download_button(
        "Download result",
        data=result.get("final_answer", ""),
        file_name=f"medha-{result['execution_id']}.md",
        mime="text/markdown",
        icon=":material/download:",
        key=f"download_{result['execution_id']}",
    )


def main() -> None:
    st.set_page_config(
        page_title="MEDHA Workspace",
        page_icon=":material/hub:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&family=Space+Grotesk:wght@500;600;700&display=swap');
        :root {
            --ink: #1c302e;
            --muted: #667772;
            --line: #d4dfd9;
            --paper: #ffffff;
            --wash: #eef3ef;
            --evergreen: #163c39;
            --teal: #277c72;
            --coral: #cf604b;
            --ochre: #bd8c35;
        }
        html, body, [class*="css"] { font-family: 'DM Sans', 'Segoe UI', sans-serif; }
        .stApp {
            color: var(--ink);
            background-color: var(--wash);
            background-image:
                radial-gradient(ellipse at 86% 0%, rgba(189,140,53,.12), transparent 28%),
                repeating-linear-gradient(0deg, transparent 0 43px, rgba(28,48,46,.025) 44px);
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(165deg, #1d4944 0%, var(--evergreen) 72%);
            border-right: 1px solid rgba(255,255,255,.12);
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #e5eeea;
        }
        [data-testid="stSidebar"] .project-kicker { color: #e5eeea; }
        [data-testid="stSidebar"] [data-testid="stAlert"] {
            background: #dce9e2;
            border: 1px solid #bdd2c7;
        }
        [data-testid="stSidebar"] [data-testid="stAlert"] p {
            color: #183b37 !important;
            font-weight: 600;
        }
        [data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            background: #f7faf7;
            border-color: rgba(255,255,255,.4);
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1440px;
            padding-top: 2rem;
            animation: arrive .4s ease-out both;
        }
        [data-testid="stForm"] {
            border: 0;
            padding: 0;
            background: transparent;
        }
        @keyframes arrive { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
        h1, h2, h3 { color: var(--ink); letter-spacing: 0; }
        h1, h2, h3 { font-family: 'Space Grotesk', 'DM Sans', sans-serif; }
        h1 { font-weight: 700; font-size: 2.45rem; line-height: 1.05; margin: .25rem 0 .45rem; }
        h2 { font-size: 1.55rem; margin-top: 1.4rem; }
        [data-testid="stTextArea"] textarea {
            background: var(--paper);
            border: 1px solid #cbd8d1;
            border-radius: 6px;
            line-height: 1.55;
            box-shadow: inset 0 1px 2px rgba(28,48,46,.035);
        }
        [data-testid="stMetric"] {
            background: var(--paper);
            border: 1px solid var(--line);
            border-top: 3px solid var(--teal);
            border-radius: 6px;
            padding: 12px 14px;
            box-shadow: 0 5px 16px rgba(28,48,46,.045);
        }
        div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
            min-height: 2.8rem;
            background: var(--coral);
            border-color: var(--coral);
            color: white;
            font-weight: 700;
            box-shadow: 0 5px 12px rgba(207,96,75,.18);
        }
        div.stButton > button, div.stFormSubmitButton > button {
            min-height: 2.8rem;
            border-radius: 5px;
            font-weight: 600;
            white-space: nowrap;
        }
        div.stButton > button:hover, div.stFormSubmitButton > button:hover {
            border-color: var(--ochre);
            color: var(--ink);
        }
        code, [data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', 'Cascadia Code', monospace; }
        .project-mark { color: #ef9b79; font-weight: 700; font-family: 'IBM Plex Mono', monospace; }
        .project-kicker { color: var(--muted); font-size: .74rem; text-transform: uppercase; letter-spacing: .08em; }
        .project-hero { padding: .3rem 0 1.25rem; border-bottom: 1px solid var(--line); margin-bottom: 1.2rem; }
        .project-hero-meta { display:flex; align-items:center; justify-content:space-between; gap:1rem; }
        .project-session { color:var(--teal); background:rgba(39,124,114,.1); border:1px solid rgba(39,124,114,.18); padding:.3rem .6rem; border-radius:4px; font:500 .68rem 'IBM Plex Mono',monospace; white-space:nowrap; }
        .project-head-row { display:flex; justify-content:space-between; align-items:end; gap:1.5rem; margin-top:.7rem; }
        .project-subtitle { color:var(--muted); margin:0; max-width:42rem; }
        @media (max-width: 700px) {
            [data-testid="stMainBlockContainer"] { padding: 1.1rem 1rem 2rem; }
            h1 { font-size: 2rem; }
            .project-head-row { align-items:start; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    selected_execution_id = None
    with st.sidebar:
        st.markdown('<div class="project-kicker"><span class="project-mark">M/</span> MEDHA WORKSPACE</div>', unsafe_allow_html=True)
        st.divider()
        provider = st.selectbox(
            "Provider",
            options=["groq", "gemini", "groq_gemini"],
            format_func=lambda value: PROVIDER_LABELS[value],
            index=0,
        )
        ready, missing_message = provider_ready(provider)
        if ready:
            st.success(f"Ready · {configured_model(provider)}", icon=":material/check_circle:")
        else:
            st.error(missing_message, icon=":material/key_off:")
        if provider == "groq_gemini":
            st.caption("Groq plans the task; Gemini handles execution and synthesis. This uses multiple requests.")
            modes = list(MODE_LABELS)
            configured_mode = settings.MEDHA_EXECUTION_MODE
            execution_mode = st.selectbox(
                "Execution mode",
                options=modes,
                index=modes.index(configured_mode),
                format_func=lambda value: MODE_LABELS[value],
            )
            profile_limit = get_execution_mode_profile(execution_mode).max_specialists
            specialist_limit = min(
                max(1, int(settings.MAX_CONCURRENT_AGENTS)),
                profile_limit if profile_limit is not None else settings.MAX_CONCURRENT_AGENTS,
            )
            max_specialists = st.number_input(
                "Number of specialists",
                min_value=1,
                max_value=specialist_limit,
                value=min(3, specialist_limit),
                step=1,
            )
        else:
            max_specialists = None
            execution_mode = None
        st.divider()
        run_history = st.session_state.get("medha_runs", [])
        if run_history:
            selected_execution_id = st.selectbox(
                "Recent executions",
                options=[item["execution_id"] for item in run_history],
                index=len(run_history) - 1,
                format_func=lambda execution_id: next(
                    f"{item['execution_id']} · {item['status']}"
                    for item in run_history
                    if item["execution_id"] == execution_id
                ),
            )
        else:
            st.caption("Completed executions will appear here.")

    st.markdown(
        "<section class='project-hero'>"
        "<div class='project-hero-meta'><div class='project-kicker'><span class='project-mark'>M/</span> DIRECT LLM WORKSPACE</div>"
        "<div class='project-session'>EPHEMERAL EXECUTION</div></div>"
        "<div class='project-head-row'><div><h1>MEDHA workspace</h1>"
        f"<p class='project-subtitle'>{'Groq plans the work; Gemini executes it through the orchestrated path.' if provider == 'groq_gemini' else 'Bring a task and its sources. MEDHA returns one direct response from the selected provider.'}</p></div>"
        "</div></section>",
        unsafe_allow_html=True,
    )

    with st.form("task_run_form", clear_on_submit=False):
        task = st.text_area(
            "Task brief",
            value=st.session_state.get("task_text", ""),
            height=150,
            placeholder="Describe the outcome you need, relevant context, and constraints...",
        )
        source_url_text = st.text_area(
            "Web sources",
            placeholder="Add approved source URLs, one per line",
            height=88,
        )
        uploads = st.file_uploader(
            "Project documents",
            type=["txt", "md", "rst", "csv", "json", "html", "htm", "pdf", "docx"],
            accept_multiple_files=True,
        )
        run_task = st.form_submit_button(
            "Run task",
            type="primary",
            icon=":material/play_arrow:",
            use_container_width=True,
        )

    st.session_state["task_text"] = task
    current_result = None

    if run_task:
        if not task.strip():
            st.error("Add a task brief to start an execution.")
        if not ready:
            st.error(f"{PROVIDER_LABELS[provider]} is not configured.")
        if task.strip() and ready:
            with st.status("MEDHA is working on your task...", expanded=True) as status:
                status.write(
                    f"{MODE_LABELS[execution_mode]} · planning with Groq; executing with Gemini · {configured_model(provider)}"
                    if provider == "groq_gemini"
                    else f"Sending one request to {configured_model(provider)}"
                )
                status.write("Retrieving supplied source context when available")
                try:
                    current_result = run_project_task(
                        task=task,
                        provider=provider,
                        uploads=uploads or [],
                        max_specialists=int(max_specialists) if max_specialists is not None else None,
                        execution_mode=execution_mode,
                        source_urls=[
                            url.strip()
                            for url in source_url_text.splitlines()
                            if url.strip()
                        ],
                    )
                    status.update(
                        label=f"Execution {current_result.get('status', 'complete').lower()}",
                        state="complete" if current_result.get("status") == "SUCCESS" else "error",
                        expanded=False,
                    )
                    run_history = st.session_state.setdefault("medha_runs", [])
                    run_history.append(current_result)
                    st.session_state["medha_runs"] = run_history[-10:]
                except Exception as error:
                    status.update(label="Execution could not be completed", state="error")
                    st.error(
                        f"MEDHA stopped ({type(error).__name__}). Check provider settings and source availability."
                    )

    if current_result is None and selected_execution_id:
        current_result = next(
            (
                item
                for item in st.session_state.get("medha_runs", [])
                if item["execution_id"] == selected_execution_id
            ),
            None,
        )
    if current_result:
        render_run(current_result)


if __name__ == "__main__":
    main()