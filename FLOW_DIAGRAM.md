# End-to-End Flow Diagram

## System Architecture Overview

```mermaid
graph TB
    subgraph Browser["Browser Client"]
        UI["index.html<br/>LiveKit JS SDK"]
    end

    subgraph FastAPI["Token Service (serve.py)"]
        TOKEN["/api/token endpoint<br/>JWT with VideoGrants"]
    end

    subgraph LiveKit["LiveKit Server (:7880)"]
        ROOM["WebRTC Room"]
        RTC["RTC Engine<br/>TCP :7881 / UDP 50000-60000"]
    end

    subgraph Worker["LiveKit Agent Worker (agent_local.py)"]
        ENTRY["entrypoint(ctx)"]
        SESSION["AgentSession"]

        subgraph AgentFSM["Agent State Machine"]
            GA["GreetingAgent"]
            AA["AuthAgent"]
            SA["ScenarioAgent"]
            UA["UnexpectedAgent"]
            CA["CorrectionAgent"]
            WA["WrapUpAgent"]
            PA["PostCallAgent"]
        end

        SD["SessionData<br/>graph, graph_state,<br/>claim/patient context"]
    end

    subgraph Brain["Graph Brain (LangGraph)"]
        GS["StateGraph (CallState)"]
        GN["greeting_node"]
        AN["auth_handler_node"]
        CN["classify_scenario_node"]
        QN["question_flow_node"]
        WN["wrap_up_node"]
    end

    subgraph ScenarioSystem["Scenario System"]
        SE["ScenarioEngine<br/>(scenario_engine.py)"]
        SC["ScenarioClassifier<br/>(scenario_classifier.py)"]
        YAML["55 YAML Scenarios<br/>+ common_questions<br/>+ ending_questions"]
    end

    subgraph Models["Model Plugins (model_plugins.py)"]
        LLM["LLM<br/>OpenAI-compatible<br/>(vLLM/Qwen3)"]
        STT["STT<br/>faster-whisper"]
        TTS["TTS<br/>Kokoro / HF API"]
        VAD["VAD<br/>Silero"]
        LCLM["LangChain LLM<br/>(thinking on/off)"]
    end

    subgraph Infra["Infrastructure Services"]
        VLLM["vLLM Server (:8000)<br/>Qwen3-8B"]
        WHISPER["Whisper Server (:18001)"]
        EMBED["SentenceTransformers<br/>all-MiniLM-L6-v2"]
    end

    UI -->|"1. GET /api/token"| TOKEN
    TOKEN -->|"2. JWT token + serverUrl"| UI
    UI -->|"3. Join room (WSS)"| ROOM
    ROOM <-->|"WebRTC audio tracks"| RTC
    RTC <-->|"Audio streams"| SESSION

    ENTRY --> SESSION
    SESSION --> AgentFSM
    SESSION --> SD

    GA -->|"hand_to_auth"| AA
    AA -->|"claim_status_received"| SA
    SA -->|"side question"| UA
    UA -->|"payer_satisfied"| SA
    SA -->|"correction needed"| CA
    CA -->|"apply_correction"| SA
    SA -->|"all questions done"| WA
    WA -->|"call_complete"| PA

    AA -->|"ainvoke"| GS
    SA -->|"ainvoke"| GS

    GS --> GN
    GS --> AN
    GS --> CN
    GS --> QN
    GS --> WN

    CN --> SC
    QN --> SE
    SC --> EMBED
    SC --> YAML
    SE --> YAML
    SE -->|"branching/yes_no<br/>LLM fallback"| LCLM

    LLM --> VLLM
    STT --> WHISPER
    LCLM --> VLLM
    SC -->|"LLM fallback"| VLLM
```

---

## Detailed Call Flow (Sequence)

```mermaid
sequenceDiagram
    participant B as Browser
    participant TS as Token Service
    participant LK as LiveKit Server
    participant W as Agent Worker
    participant VAD as Silero VAD
    participant STT as Whisper STT
    participant LLM as vLLM (Qwen3)
    participant TTS as Kokoro TTS
    participant GB as Graph Brain
    participant SE as Scenario Engine

    Note over B,SE: === Connection Phase ===
    B->>TS: GET /api/token
    TS-->>B: JWT + serverUrl
    B->>LK: Join room (WSS)
    LK->>W: Dispatch job → entrypoint(ctx)
    W->>W: ctx.connect(), build_claim_graph()
    W->>W: Start GreetingAgent

    Note over B,SE: === Greeting Phase ===
    W->>LLM: GreetingAgent instructions
    LLM-->>W: Greeting response
    W->>TTS: Synthesize greeting
    TTS-->>LK: Audio stream
    LK-->>B: Play greeting audio

    Note over B,SE: === Authentication Phase ===
    W->>W: hand_to_auth → AuthAgent
    B->>LK: User speaks (mic audio)
    LK->>W: Audio track
    W->>VAD: Detect speech segments
    VAD-->>W: Speech detected
    W->>STT: Transcribe audio
    STT-->>W: User text
    W->>LLM: AuthAgent verifies caller
    LLM-->>W: Auth response
    W->>TTS: Synthesize reply
    TTS-->>LK: Audio
    LK-->>B: Play audio

    Note over B,SE: === Scenario Classification ===
    W->>W: claim_status_received tool
    W->>GB: ainvoke(graph_state) phase=classifying
    GB->>SE: Get scenario summaries
    SE-->>GB: 55 scenario names/descriptions
    GB->>LLM: Classify caller intent
    LLM-->>GB: scenario_id + first question
    GB-->>W: Updated state → ScenarioAgent

    Note over B,SE: === Question Flow (repeating) ===
    W->>TTS: Ask current question
    TTS-->>LK: Audio
    LK-->>B: Play question
    B->>LK: User answers (audio)
    LK->>W: Audio track
    W->>VAD: Segment speech
    W->>STT: Transcribe
    STT-->>W: Answer text
    W->>W: answer_received tool
    W->>LLM: Classify answer type (A/A+Q/Q/C)
    LLM-->>W: Classification result

    alt Answer (A or A+Q)
        W->>W: process_answer tool
        W->>GB: ainvoke → question_flow_node
        GB->>SE: resolve_next_question(scenario, current_q, answer)
        alt Linear flow
            SE-->>GB: Next question in sequence
        else Yes/No branch
            SE->>SE: Regex match yes/no
            opt Ambiguous
                SE->>LLM: LLM classify yes/no
                LLM-->>SE: Classification
            end
            SE-->>GB: Branched next question
        else Multi-option branch
            SE->>SE: Fuzzy match options
            opt Low confidence
                SE->>LLM: LLM pick option
                LLM-->>SE: Selected option
            end
            SE-->>GB: Branched next question
        end
        GB-->>W: Next question text
    else Side question (Q)
        W->>W: → UnexpectedAgent
        W->>LLM: Answer side question
        LLM-->>W: Response
        W->>TTS: Speak response
        W->>W: payer_satisfied → back to ScenarioAgent
    else Correction (C)
        W->>W: → CorrectionAgent
        W->>LLM: Confirm correction
        LLM-->>W: Response
        W->>W: apply_correction → may re-classify
    end

    Note over B,SE: === Wrap-Up Phase ===
    W->>W: All scenario questions done
    W->>W: → WrapUpAgent
    W->>SE: get_ending_questions_list()
    SE-->>W: E1 (claim#), E2 (reference#), E3 (notes)
    W->>TTS: Ask ending questions
    B->>LK: User answers
    W->>W: call_complete tool

    Note over B,SE: === Post-Call ===
    W->>W: → PostCallAgent
    W->>W: Log call summary
    W->>LLM: Generate summary
    LLM-->>W: Summary text
```

---

## Agent State Machine

```mermaid
stateDiagram-v2
    [*] --> GreetingAgent: Session starts
    GreetingAgent --> AuthAgent: hand_to_auth()

    AuthAgent --> ScenarioAgent: claim_status_received()
    note right of AuthAgent: Verifies caller identity<br/>Seeds graph with claim context

    ScenarioAgent --> UnexpectedAgent: Side question detected
    UnexpectedAgent --> ScenarioAgent: payer_satisfied()

    ScenarioAgent --> CorrectionAgent: Correction requested
    CorrectionAgent --> ScenarioAgent: apply_correction()
    CorrectionAgent --> ScenarioAgent: cancel_correction()

    ScenarioAgent --> WrapUpAgent: All questions answered
    note right of ScenarioAgent: Drives YAML question flow<br/>linear / yes_no / branching

    WrapUpAgent --> PostCallAgent: call_complete()
    note right of WrapUpAgent: Ending questions<br/>(claim#, reference#, notes)

    PostCallAgent --> [*]: Session ends
    note right of PostCallAgent: Logs call summary
```

---

## LangGraph State Phases

```mermaid
stateDiagram-v2
    [*] --> greeting
    greeting --> auth: Greeting complete
    auth --> classifying: Caller verified + claim status
    classifying --> questioning: Scenario identified
    questioning --> questioning: Next question resolved
    questioning --> wrap_up: All questions done / ENDING_QUESTIONS
    wrap_up --> ended: Ending questions complete
    ended --> [*]

    note right of classifying: ScenarioClassifier<br/>Embedding cosine sim → top-K<br/>LLM fallback if low confidence
    note right of questioning: ScenarioEngine.resolve_next_question()<br/>linear → next<br/>yes_no → regex + LLM<br/>branching → fuzzy + LLM
```

---

## Infrastructure Topology

```mermaid
graph LR
    subgraph Client
        BROWSER["Browser :3000"]
    end

    subgraph Services
        LIVEKIT["LiveKit Server :7880"]
        VLLM["vLLM (Qwen3-8B) :8000"]
        WHISPER["faster-whisper :18001"]
        AGENT["Agent Worker :18081"]
        TOKENAPI["Token API :3000"]
    end

    subgraph LocalModels["Local Models"]
        KOKORO["Kokoro TTS (in-process)"]
        SILERO["Silero VAD (in-process)"]
        MINILM["all-MiniLM-L6-v2 (in-process)"]
    end

    BROWSER <-->|"WSS"| LIVEKIT
    BROWSER -->|"HTTP"| TOKENAPI
    LIVEKIT <-->|"gRPC"| AGENT
    AGENT -->|"HTTP /v1/chat/completions"| VLLM
    AGENT -->|"HTTP /v1/audio/transcriptions"| WHISPER
    AGENT --- KOKORO
    AGENT --- SILERO
    AGENT --- MINILM
```

---

## Data Flow Summary

| Step | Component | Input | Output |
|------|-----------|-------|--------|
| 1 | Browser | User clicks connect | Token request |
| 2 | Token Service | API key/secret | JWT token |
| 3 | LiveKit | Browser joins | WebRTC room |
| 4 | Agent Worker | Job dispatched | Session initialized |
| 5 | Silero VAD | Raw audio | Speech segments |
| 6 | Whisper STT | Speech audio | Transcribed text |
| 7 | vLLM (Qwen3) | Agent prompt + context | Response text |
| 8 | Kokoro TTS | Response text | Synthesized audio |
| 9 | Graph Brain | Messages + state | Next phase/question |
| 10 | Scenario Engine | Current Q + answer | Next question (YAML) |
| 11 | Scenario Classifier | Caller intent text | Matched scenario ID |
