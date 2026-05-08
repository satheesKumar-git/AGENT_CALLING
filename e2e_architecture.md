# Annexmed voice agent — end-to-end architecture

**Raster / print:** open [`e2e_architecture.svg`](e2e_architecture.svg) in a browser and export or screenshot.

**Below:** Mermaid diagrams — they render as **diagram images** in GitHub, GitLab, many IDEs (Markdown preview), and [Mermaid Live Editor](https://mermaid.live) (export PNG/SVG from there).

---

## 1. System overview (layers)

```mermaid
flowchart TB
  subgraph client["Client"]
    B["Browser: mic / speakers<br/>livekit_client/index.html"]
    T["Token API<br/>livekit_client/serve.py · FastAPI :3000<br/>GET /api/token → JWT"]
  end

  subgraph livekit["LiveKit"]
    L["LiveKit server<br/>WebRTC room · SFU<br/>LIVEKIT_URL"]
  end

  subgraph worker["Agent worker — agent_local.py"]
    direction TB
    S["AgentSession + VAD Silero"]
    G["GreetingAgent<br/>STT · LLM · TTS"]
    A["AuthAgent<br/>verify · status → tool"]
    Q["ScenarioAgent<br/>ask pending_response · process_answer"]
    W["WrapUpAgent<br/>summary · goodbye"]
    S --> G --> A --> Q
    Q -->|"loop"| Q
    Q --> W
  end

  subgraph brain["LangGraph — graph_brain.py"]
    GR["build_claim_graph<br/>greeting → auth → classify →<br/>question_flow → closing → wrap_up"]
  end

  subgraph data["Scenarios"]
    SE["scenario_engine.py"]
    Y["all_scenarios/*.yaml"]
    SE --- Y
  end

  subgraph models["Inference model_plugins.py"]
    LLM["LLM: OPENAI_BASE_URL + LLM_MODEL"]
    STT["STT: LOCAL_STT_URL + WHISPER_MODEL"]
    TTS["TTS: TTS_BACKEND kokoro/hf"]
  end

  B -->|"WebRTC audio"| L
  B --> T
  T -.->|"join"| B
  L <-->|"audio tracks"| worker
  A -->|"graph.ainvoke"| GR
  Q -->|"graph.ainvoke"| GR
  GR --> SE
  worker --> LLM
  worker --> STT
  worker --> TTS
```

---

## 2. LangGraph state machine (claim call)

```mermaid
flowchart LR
  START([START]) --> R{route by<br/>call_phase}
  R -->|greeting| G[greeting_node]
  R -->|auth| AU[auth_handler_node]
  R -->|classifying| CL[classify_scenario_node]
  R -->|questioning| QF[question_flow_node]
  R -->|closing_questions| CQ[closing_questions_node]
  R -->|wrap_up / ended| WU[wrap_up_node]

  G --> AU
  AU -->|still auth| AU
  AU -->|classifying| CL
  AU -->|wrap_up| WU
  CL --> END1([END])
  QF --> END2([END])
  CQ --> END3([END])
  WU --> END4([END])
```

---

## 3. LiveKit agent handoffs vs graph

```mermaid
sequenceDiagram
  participant U as Insurance rep (browser audio)
  participant L as LiveKit
  participant GA as GreetingAgent
  participant AA as AuthAgent
  participant SA as ScenarioAgent
  participant G as LangGraph
  participant E as ScenarioEngine + YAML

  U->>L: speech
  L->>GA: STT text
  GA->>U: TTS (intro + ask status)
  GA->>AA: tool hand_to_auth
  loop Until status
    U->>L: speech
    L->>AA: STT
    AA->>U: TTS (verify or hold)
  end
  AA->>G: claim_status_received → ainvoke(classifying)
  G->>E: match scenario / branch questions
  G-->>AA: pending_response, state
  AA->>SA: new ScenarioAgent(first question)
  loop Questions + closing
    U->>L: speech
    L->>SA: STT
    SA->>U: TTS (current question)
    SA->>G: process_answer → ainvoke
    G->>E: resolve_next_question
    G-->>SA: next pending_response or wrap_up
  end
```

---

## 4. Text-only path (no voice)

```mermaid
flowchart LR
  TC["test_chat.py"] --> GN["greeting_node"]
  TC --> GR["build_claim_graph<br/>ainvoke per turn"]
  GR --> SE["scenario_engine.py"]
  SE --> Y["all_scenarios/*.yaml"]
  TC --> LC["make_langchain_llm<br/>OpenAI-compatible HTTP"]
```

---

### Export Mermaid as PNG/SVG

1. Copy a `mermaid` code block into [Mermaid Live Editor](https://mermaid.live).
2. Use **Actions → PNG/SVG**.

Or use the CLI: `npx @mermaid-js/mermaid-cli -i diagram.mmd -o out.png` if you add a `.mmd` file.
