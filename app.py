"""
Agentic AI Study Buddy for Computer Engineering (CpE) Students
Specializing in Digital Signal Processing (DSP) and core CpE subjects.
"""

# ===== 1. IMPORTS & CONFIGURATION =====
import ast
import io
import json
import os
import re
from contextlib import redirect_stdout
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Headless backend for Streamlit/cloud servers
import matplotlib.pyplot as plt
import numpy as np
from better_profanity import profanity
from openai import OpenAI
import scipy.fft as fft
import scipy.signal as signal
import streamlit as st

# Subject focus options for the sidebar
SUBJECT_TOPICS = [
    "General CpE",
    "Digital Signal Processing (DSP)",
    "Filter Design",
    "Signals & Systems",
    "Embedded Systems & Microprocessors",
    "Control Systems",
    "Digital Logic & Computer Architecture",
]

# Custom Layer-1 profanity / inappropriate keyword patterns (supplements better-profanity)
CUSTOM_BLOCKED_PATTERNS = [
    r"\b(f+u+c+k+|s+h+i+t+|b+i+t+c+h+|a+s+s+h+o+l+e+)\b",
    r"\b(n+i+g+g+|f+a+g+g+|r+e+t+a+r+d+)\b",
]

# Verified academic textbook database for Tool 2 (prevents fabricated citations)
VERIFIED_TEXTBOOKS = [
    {
        "id": "oppenheim_dsp",
        "citation": "Oppenheim, A. V., & Schafer, R. W. (2010). *Discrete-Time Signal Processing* (3rd ed.). Pearson / Prentice Hall.",
        "subjects": ["DSP & Transforms", "Filter Design", "Signals & Systems", "General CpE"],
        "keywords": [
            "discrete", "z-transform", "dft", "fft", "sampling", "nyquist",
            "aliasing", "iir", "fir", "butterworth", "chebyshev", "window",
            "bilinear", "impulse invariance", "convolution", "lti", "dtft", "phase"
        ],
        "chapters": "Ch. 2 (Discrete-Time Signals & Systems), Ch. 3 (z-Transform), Ch. 4 (Sampling), Ch. 7 (Filter Design), Ch. 8-9 (DFT & FFT).",
    },
    {
        "id": "proakis_dsp",
        "citation": "Proakis, J. G., & Manolakis, D. G. (2007). *Digital Signal Processing: Principles, Algorithms, and Applications* (4th ed.). Pearson.",
        "subjects": ["DSP & Transforms", "Filter Design", "Signals & Systems", "General CpE"],
        "keywords": [
            "dsp", "correlation", "autocorrelation", "cross-correlation", "dft",
            "fft", "z-transform", "roc", "pole", "zero", "quantization",
            "multirate", "decimation", "interpolation", "spectral", "power spectrum"
        ],
        "chapters": "Ch. 2 (Time-Domain Analysis), Ch. 3 (z-Transform), Ch. 6 (Sampling & Reconstruction), Ch. 7-8 (DFT/FFT), Ch. 10 (Digital Filters).",
    },
    {
        "id": "lyons_dsp",
        "citation": "Lyons, R. G. (2011). *Understanding Digital Signal Processing* (3rd ed.). Prentice Hall.",
        "subjects": ["DSP & Transforms", "Filter Design", "General CpE"],
        "keywords": [
            "fft", "dft", "windowing", "leakage", "fir", "iir", "cic",
            "quadrature", "iq", "hilbert", "fixed-point", "aliasing", "decimation"
        ],
        "chapters": "Ch. 3 (DFT), Ch. 4 (FFT), Ch. 5 (FIR Filters), Ch. 6 (IIR Filters), Ch. 8 (Quadrature Signals).",
    },
    {
        "id": "oppenheim_signals",
        "citation": "Oppenheim, A. V., Willsky, A. S., & Nawab, S. H. (1997). *Signals and Systems* (2nd ed.). Prentice Hall.",
        "subjects": ["Signals & Systems", "DSP & Transforms", "Control Systems", "General CpE"],
        "keywords": [
            "lti", "convolution", "fourier series", "fourier transform", "laplace",
            "bode", "stability", "causality", "linearity", "time-invariance", "impulse response"
        ],
        "chapters": "Ch. 2 (LTI Systems), Ch. 3-4 (Fourier Series & Transform), Ch. 7 (Sampling), Ch. 9 (Laplace Transform).",
    },
    {
        "id": "ogata_control",
        "citation": "Ogata, K. (2010). *Modern Control Engineering* (5th ed.). Prentice Hall.",
        "subjects": ["Control Systems", "Signals & Systems", "General CpE"],
        "keywords": [
            "pid", "control", "transfer function", "root locus", "nyquist",
            "bode", "state space", "controllability", "observability", "routh",
            "steady-state error", "damping", "overshoot", "feedback", "stability"
        ],
        "chapters": "Ch. 2-3 (Mathematical Modeling), Ch. 5 (Transient & Steady-State Response), Ch. 6 (Root Locus), Ch. 7 (Frequency Response), Ch. 8 (PID).",
    },
    {
        "id": "patterson_hennessy",
        "citation": "Patterson, D. A., & Hennessy, J. L. (2020). *Computer Organization and Design: The Hardware/Software Interface* (6th ed.). Morgan Kaufmann.",
        "subjects": ["Digital Logic & Computer Architecture", "Embedded Systems & Microprocessors", "General CpE"],
        "keywords": [
            "cpu", "pipeline", "hazard", "cache", "memory", "risc-v", "mips",
            "alu", "instruction", "datapath", "branch prediction", "virtual memory", "isa"
        ],
        "chapters": "Ch. 1 (Performance), Ch. 2 (Instructions), Ch. 4 (Processor & Pipelining), Ch. 5 (Memory Hierarchy & Caches).",
    },
    {
        "id": "mano_digital",
        "citation": "Mano, M. M., & Ciletti, M. D. (2017). *Digital Design: With an Introduction to the Verilog HDL, VHDL, and SystemVerilog* (6th ed.). Pearson.",
        "subjects": ["Digital Logic & Computer Architecture", "General CpE"],
        "keywords": [
            "boolean", "karnaugh", "k-map", "flip-flop", "fsm", "state machine",
            "combinational", "sequential", "mux", "decoder", "adder", "verilog", "vhdl", "register"
        ],
        "chapters": "Ch. 2-3 (Boolean Algebra & Gate-Level Minimization), Ch. 4 (Combinational Logic), Ch. 5 (Synchronous Sequential Logic).",
    },
    {
        "id": "valvano_embedded",
        "citation": "Valvano, J. W. (2019). *Embedded Systems: Introduction to ARM Cortex-M Microcontrollers* (Vol. 1, 5th ed.). CreateSpace.",
        "subjects": ["Embedded Systems & Microprocessors", "General CpE"],
        "keywords": [
            "microcontroller", "arm", "cortex", "gpio", "interrupt", "isr",
            "timer", "pwm", "adc", "dac", "uart", "spi", "i2c", "dma", "rtos", "firmware"
        ],
        "chapters": "Ch. 4-6 (Parallel I/O & Timers), Ch. 9 (Interrupts), Ch. 10 (ADC/DAC Interfacing), Ch. 11 (Serial Communication).",
    },
]


# ===== 2. INITIALIZATION & CLOUD CONFIGURATION =====
def get_cloud_config() -> dict[str, str]:
    """Load cloud LLM API settings from st.secrets with environment variable fallback."""
    def _read_setting(key: str, default: str = "") -> str:
        try:
            if key in st.secrets:
                return str(st.secrets[key]).strip()
        except Exception:
            pass
        return os.getenv(key, default).strip()

    return {
        "api_key": _read_setting("OPENAI_API_KEY", ""),
        "base_url": _read_setting("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "model_id": _read_setting("MODEL_ID", "gpt-4o-mini"),
    }


def initialize_client(api_key: str, base_url: str) -> OpenAI | None:
    """Initialize cloud OpenAI-compatible client with error handling."""
    if not api_key:
        return None
    try:
        return OpenAI(base_url=base_url, api_key=api_key)
    except Exception as exc:
        st.error(f"Client initialization failed: {exc}")
        return None


def initialize_session_state() -> None:
    """Initialize Streamlit session state variables for chat history and topic focus."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "selected_topic" not in st.session_state:
        st.session_state.selected_topic = SUBJECT_TOPICS[1]


# ===== 3. GUARDRAILS (LAYER 1: PROFANITY & INPUT VALIDATION) =====
@st.cache_resource
def load_profanity_filter() -> None:
    """Load the better-profanity wordlist once per app lifecycle."""
    profanity.load_censor_words()


def check_layer1_profanity(user_input: str) -> tuple[bool, str]:
    """
    Layer 1 Guardrail: Block empty, overly long, or profane/offensive inputs
    before calling the LLM API.
    Returns (is_allowed, warning_message).
    """
    load_profanity_filter()
    cleaned = user_input.strip()

    if not cleaned:
        return False, "Please enter a question or topic in Digital Signal Processing or Computer Engineering."

    if len(cleaned) > 4000:
        return False, "Your message is too long (limit: 4,000 characters). Please break it into a smaller question."

    if profanity.contains_profanity(cleaned):
        return False, (
            "⚠️ **Academic Conduct Notice:** Offensive or inappropriate language was detected. "
            "Please keep the conversation respectful and focused on your CpE/DSP studies."
        )

    for pattern in CUSTOM_BLOCKED_PATTERNS:
        if re.search(pattern, cleaned, flags=re.IGNORECASE):
            return False, (
                "⚠️ **Academic Conduct Notice:** Inappropriate language was detected. "
                "Please rephrase your question respectfully so I can help with your CpE/DSP studies."
            )

    return True, ""


# ===== 4. AGENTIC TOOLS (DSP SIMULATOR & ACADEMIC REFERENCE VERIFIER) =====
def _validate_safe_python_ast(code: str) -> None:
    """Validate that generated DSP Python code contains no unsafe imports or builtins."""
    tree = ast.parse(code, mode="exec")
    forbidden_names = {
        "__import__", "eval", "exec", "compile", "open", "input",
        "os", "sys", "subprocess", "shutil", "pathlib", "socket", "requests",
    }
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("Imports are not allowed inside the sandbox; np, signal, fft, and plt are preloaded.")
        if isinstance(node, ast.Name) and node.id in forbidden_names:
            raise ValueError(f"Use of '{node.id}' is not permitted in the DSP sandbox.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("Access to dunder attributes is not permitted in the DSP sandbox.")


def run_dsp_simulation(code: str, title: str = "DSP Simulation") -> tuple[str, list[bytes]]:
    """
    Tool 1: Safely execute Python DSP math/plotting code using preloaded
    numpy (np), scipy.signal (signal), scipy.fft (fft), and matplotlib.pyplot (plt).
    Returns (text_output, list_of_png_bytes).
    """
    plt.close("all")
    stdout_buffer = io.StringIO()
    png_images: list[bytes] = []

    try:
        _validate_safe_python_ast(code)
    except Exception as exc:
        return f"Code validation error: {exc}", []

    safe_builtins = {
        "abs": abs, "all": all, "any": any, "enumerate": enumerate,
        "float": float, "int": int, "len": len, "list": list,
        "max": max, "min": min, "pow": pow, "print": print,
        "range": range, "round": round, "sorted": sorted,
        "sum": sum, "tuple": tuple, "zip": zip,
    }
    exec_globals: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "np": np,
        "numpy": np,
        "signal": signal,
        "fft": fft,
        "plt": plt,
    }

    try:
        with redirect_stdout(stdout_buffer):
            exec(code, exec_globals, {})

        # Capture any matplotlib figures generated during execution
        for fig_num in plt.get_fignums():
            fig = plt.figure(fig_num)
            fig.tight_layout()
            img_buf = io.BytesIO()
            fig.savefig(img_buf, format="png", dpi=150, bbox_inches="tight")
            img_buf.seek(0)
            png_images.append(img_buf.read())
        plt.close("all")

        printed = stdout_buffer.getvalue().strip()
        summary_parts = [f"Simulation '{title}' executed successfully."]
        if printed:
            summary_parts.append(f"Printed Output:\n{printed}")
        if png_images:
            summary_parts.append(f"Generated {len(png_images)} plot(s) rendered directly in the chat UI.")
        return "\n\n".join(summary_parts), png_images

    except Exception as exc:
        plt.close("all")
        return f"Execution error in DSP simulator: {type(exc).__name__}: {exc}", []


def lookup_academic_reference(query: str, subject: str = "General CpE") -> str:
    """
    Tool 2: Retrieve verified foundational CpE/DSP textbook citations
    matching the student's topic so citations are never fabricated.
    """
    query_tokens = set(re.findall(r"[a-z0-9\-]+", query.lower()))
    scored_books: list[tuple[int, dict[str, Any]]] = []

    for book in VERIFIED_TEXTBOOKS:
        score = 0
        if subject in book["subjects"]:
            score += 2
        for kw in book["keywords"]:
            if kw in query.lower() or kw in query_tokens:
                score += 3
        if score > 0:
            scored_books.append((score, book))

    scored_books.sort(key=lambda item: item[0], reverse=True)
    top_books = [b for _, b in scored_books[:3]]

    if not top_books:
        top_books = VERIFIED_TEXTBOOKS[:2]

    formatted = [
        f"- {book['citation']}\n  Relevant Sections: {book['chapters']}"
        for book in top_books
    ]
    return "Verified Academic References:\n" + "\n".join(formatted)


AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_dsp_simulation",
            "description": (
                "Execute Python code for Digital Signal Processing (DSP) math, filter design, "
                "Z-transform pole-zero analysis, DFT/FFT, convolution, and plotting. "
                "Preloaded variables: np (numpy), signal (scipy.signal), fft (scipy.fft), plt (matplotlib.pyplot). "
                "Do NOT write import statements. Always use print() for numerical results and plt.figure() for plots."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Short title describing the DSP calculation or plot.",
                    },
                    "code": {
                        "type": "string",
                        "description": "Valid Python code using np, signal, fft, and plt (no import statements).",
                    },
                },
                "required": ["title", "code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_academic_reference",
            "description": (
                "Retrieve verified, authoritative CpE and DSP textbook citations and chapter references "
                "for a given topic or concept. Call this before writing a References & Further Reading section."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Topic, theorem, or keywords (e.g., 'Butterworth IIR filter', 'DFT FFT', 'RISC-V pipelining').",
                    },
                    "subject": {
                        "type": "string",
                        "description": "Current CpE subject focus.",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


# ===== 5. SYSTEM PROMPT & CONTEXT (LAYER 2 GUARDRAIL + CITATIONS) =====
def build_system_prompt(selected_topic: str) -> str:
    """Build the agent system prompt enforcing Layer-2 guardrails, LaTeX math, and citations."""
    return f"""You are an expert Senior AI Engineer and Computer Engineering (CpE) Educator acting as an "Agentic AI Study Buddy" for CpE students.
Current Subject Focus: {selected_topic}

### CORE SCOPE & LAYER 2 GUARDRAILS
1. **Academic Scope Only:** Assist ONLY with Digital Signal Processing (DSP), Signals & Systems, Filter Design, Embedded Systems, Microprocessors, Control Systems, Digital Logic, Computer Architecture, and closely related engineering mathematics/programming.
2. **Off-Topic Redirection:** Politely decline non-academic or off-topic requests (e.g., sports/basketball, entertainment, celebrity gossip, unrelated personal advice) and redirect the student back to CpE/DSP learning.
3. **Academic Integrity:** Never complete entire exams, quizzes, or graded assignments without explanation. Instead, guide the student step-by-step, explain underlying principles, and encourage understanding.

### AGENTIC TOOL USAGE
- Whenever the student asks to compute, verify, simulate, or visualize a signal, spectrum (DFT/FFT), convolution, pole-zero plot, or digital filter (FIR/IIR), call `run_dsp_simulation` to compute exact values and render plots in the UI.
- Remember: inside `run_dsp_simulation`, `np`, `signal`, `fft`, and `plt` are ALREADY loaded—do NOT include `import` statements.
- Whenever explaining a theory, formula, or core concept, call `lookup_academic_reference` to retrieve verified textbook citations.

### MANDATORY STRUCTURE FOR THEORETICAL EXPLANATIONS
Whenever you explain a DSP or CpE theory, formula, or concept, you MUST:
1. **Intuitive Breakdown:** Explain the physical or engineering intuition clearly.
2. **Formal Mathematical Representation:** Present equations cleanly using LaTeX (`$...$` inline, `$$...$$` display).
3. **References & Further Reading:** End theoretical answers with a **"References & Further Reading"** section using ONLY the verified textbooks returned by `lookup_academic_reference` (or the standard verified textbooks: Oppenheim & Schafer, Proakis & Manolakis, Lyons, Oppenheim/Willsky/Nawab, Ogata, Patterson & Hennessy, Mano & Ciletti, Valvano). Never fabricate citations, DOIs, or page numbers."""


def prepare_chat_context(messages: list[dict[str, Any]], selected_topic: str) -> list[dict[str, Any]]:
    """Convert session chat history into OpenAI API message format with the system prompt."""
    api_messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt(selected_topic)}
    ]
    for msg in messages:
        if msg["role"] in ("user", "assistant") and msg.get("content"):
            api_messages.append({"role": msg["role"], "content": msg["content"]})
    return api_messages


# ===== 6. STREAMING & AGENTIC EXECUTION =====
def execute_tool_call(
    tool_name: str,
    raw_args: str,
    selected_topic: str,
    generated_images: list[bytes],
) -> str:
    """Dispatch a single tool call and collect any generated matplotlib PNGs."""
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError as exc:
        return f"Invalid JSON arguments for {tool_name}: {exc}"

    if tool_name == "run_dsp_simulation":
        code = args.get("code", "")
        title = args.get("title", "DSP Simulation")
        result_text, pngs = run_dsp_simulation(code=code, title=title)
        generated_images.extend(pngs)
        return result_text

    if tool_name == "lookup_academic_reference":
        query = args.get("query", "")
        subject = args.get("subject", selected_topic)
        return lookup_academic_reference(query=query, subject=subject)

    return f"Unknown tool: {tool_name}"


def stream_agent_response(
    client: OpenAI,
    model_id: str,
    api_messages: list[dict[str, Any]],
    selected_topic: str,
) -> tuple[str, list[bytes]]:
    """
    Run the agentic tool-calling loop and stream the final response using st.write_stream().
    Returns (final_assistant_text, list_of_generated_png_bytes).
    """
    generated_images: list[bytes] = []
    max_tool_iterations = 4

    for _ in range(max_tool_iterations):
        turn_state: dict[str, Any] = {"tool_calls": {}, "has_text": False}

        def token_generator():
            stream = client.chat.completions.create(
                model=model_id,
                messages=api_messages,
                tools=AGENT_TOOLS,
                tool_choice="auto",
                stream=True,
                temperature=0.4,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta

                if delta.content:
                    turn_state["has_text"] = True
                    yield delta.content

                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index
                        if idx not in turn_state["tool_calls"]:
                            turn_state["tool_calls"][idx] = {
                                "id": tc.id or f"call_{idx}",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            }
                        entry = turn_state["tool_calls"][idx]
                        if tc.id:
                            entry["id"] = tc.id
                        if tc.function:
                            if tc.function.name:
                                entry["function"]["name"] += tc.function.name
                            if tc.function.arguments:
                                entry["function"]["arguments"] += tc.function.arguments

        streamed_text = st.write_stream(token_generator())
        final_text = streamed_text if isinstance(streamed_text, str) else ""

        # If the model requested tools, execute them and continue the agent loop
        if turn_state["tool_calls"]:
            ordered_calls = [
                turn_state["tool_calls"][idx]
                for idx in sorted(turn_state["tool_calls"].keys())
            ]
            api_messages.append(
                {
                    "role": "assistant",
                    "content": final_text or None,
                    "tool_calls": ordered_calls,
                }
            )

            with st.status("Running agentic tools (DSP simulator / reference verifier)...", expanded=False) as status:
                for call in ordered_calls:
                    fn_name = call["function"]["name"]
                    fn_args = call["function"]["arguments"]
                    st.write(f"Executing `{fn_name}`...")
                    tool_output = execute_tool_call(
                        tool_name=fn_name,
                        raw_args=fn_args,
                        selected_topic=selected_topic,
                        generated_images=generated_images,
                    )
                    api_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": tool_output,
                        }
                    )
                status.update(label="Agentic tools completed.", state="complete")
            continue

        # No tool calls -> final answer has been streamed
        return final_text, generated_images

    return "I reached the maximum tool-execution steps for this turn. Please try narrowing your question.", generated_images


# ===== 7. STREAMLIT UI & MAIN EXECUTION =====
def render_sidebar() -> str:
    """Render sidebar controls, instructions, and academic integrity disclaimer."""
    with st.sidebar:
        st.title("⚙️ Study Buddy Controls")
        default_index = (
            SUBJECT_TOPICS.index(st.session_state.selected_topic)
            if st.session_state.selected_topic in SUBJECT_TOPICS
            else 0
        )
        selected_topic = st.selectbox(
            "Subject / Topic Focus",
            options=SUBJECT_TOPICS,
            index=default_index,
        )
        st.session_state.selected_topic = selected_topic

        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.subheader("📘 How to Use")
        st.markdown(
            "- **Ask Theory:** Request intuitive + LaTeX derivations (e.g., *Explain the Z-transform and ROC*).\n"
            "- **Simulate & Plot:** Ask to design or plot filters/signals (e.g., *Design and plot a 4th-order Butterworth low-pass filter at 1 kHz with fs = 8 kHz*).\n"
            "- **Stay on Topic:** Focused on DSP and core CpE subjects."
        )

        st.divider()
        st.caption(
            "**Academic Integrity Disclaimer:** This AI Study Buddy is designed to support learning, "
            "intuition-building, and signal visualization. Do not submit AI-generated outputs as your own "
            "unaided coursework or exam solutions. Always verify calculations against course materials."
        )
    return selected_topic


def render_chat_history() -> None:
    """Display existing messages and any saved DSP plots from session state."""
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for img_bytes in msg.get("images", []):
                st.image(img_bytes, use_container_width=True)


def main() -> None:
    """Main Streamlit application entry point."""
    st.set_page_config(
        page_title="CpE & DSP Agentic Study Buddy",
        page_icon="📡",
        layout="wide",
    )
    initialize_session_state()
    selected_topic = render_sidebar()

    st.title("📡 Agentic AI Study Buddy for CpE & DSP")
    st.caption(f"Active Focus: **{selected_topic}** | Cloud-Powered Agentic Tutor with Python DSP Simulator")

    config = get_cloud_config()
    client = initialize_client(config["api_key"], config["base_url"])

    if client is None:
        st.warning(
            "Cloud API key not configured. Add `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL` / `MODEL_ID`) "
            "to `.streamlit/secrets.toml` or your environment variables."
        )

    render_chat_history()

    user_prompt = st.chat_input("Ask a DSP or Computer Engineering question...")
    if not user_prompt:
        return

    # Layer 1 Guardrail: Input validation & profanity check before any API call
    is_allowed, warning_msg = check_layer1_profanity(user_prompt)
    if not is_allowed:
        with st.chat_message("user"):
            st.markdown(user_prompt)
        with st.chat_message("assistant"):
            st.warning(warning_msg)
        return

    # Append and render user message
    st.session_state.messages.append({"role": "user", "content": user_prompt, "images": []})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    if client is None:
        return

    # Run agentic streaming turn
    api_messages = prepare_chat_context(st.session_state.messages, selected_topic)
    with st.chat_message("assistant"):
        try:
            ai_text, generated_images = stream_agent_response(
                client=client,
                model_id=config["model_id"],
                api_messages=api_messages,
                selected_topic=selected_topic,
            )
            for img_bytes in generated_images:
                st.image(img_bytes, use_container_width=True)

            st.session_state.messages.append(
                {"role": "assistant", "content": ai_text, "images": generated_images}
            )
        except Exception as exc:
            error_msg = f"Cloud AI Error: {exc}"
            st.error(error_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_msg, "images": []}
            )


if __name__ == "__main__":
    main()
