import os
import sys
import logging
import re
from typing import List, Optional, TypedDict, Annotated
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from groq import Groq
from dotenv import load_dotenv

# Import LangGraph components
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

# Import mappings and specialist tools from root
import asset_mapping as am
from tools_industrial import analyze_smoke_incident
# Environment Setup
load_dotenv()
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'
# Robust path resolution for backend components
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
backend_path = os.path.join(project_root, 'backend')
if backend_path not in sys.path:
    sys.path.append(backend_path)



# Global LLM Configuration
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
TIME_STEPS = 30

app = FastAPI(title="The Foreman: Multi-Agent Industrial Supervisor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    history: list = []

# --- 🧠 LANGGRAPH MULTI-AGENT STATE MACHINE ---

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], "The chat history"]
    next_node: str
    tool_outputs: List[dict]
    root_cause_analysis: str
    recommendations: str
    final_response: str

def supervisor_node(state: AgentState):
    """The Root Supervisor that routes to experts."""
    last_message = state['messages'][-1].content
    
    # 1. Deterministic Guardrail Override: 
    # If the query contains any known room name, FORCE routing to smoke_expert instantly!
    query_lower = last_message.lower()
    for room_name in am.FLAT_MAPPINGS.values():
        if room_name.lower() in query_lower:
            logger.info(f"Guardrail trigger: '{room_name}' detected. Routing to incident expert.")
            return {"next_node": 'smoke_expert'}
    
    prompt = f"""
    You are 'The Foreman', an Incident Manager Supervisor.
    User Query: {last_message}
    
    Identify the user's intent:
    - If they ask about smoke alarms, sensors, fire, or specific rooms (e.g., 'Check canteen smoke', 'Any smoke alarms going off?'), set next_node to 'smoke_expert'.
    - If user asks about anything about previous query, then analyze that query and provide the response.
    - If it's a general greeting, set next_node to 'FINISH'.
    
    Return ONLY the node name: 'smoke_expert', or 'FINISH'.
    """
    
    response = llm.invoke(prompt).content.strip().lower()
    
    if 'smoke' in response:
        next_node = 'smoke_expert'
    else:
        next_node = 'FINISH'
        
    return {"next_node": next_node}

def smoke_expert_node(state: AgentState):
    """Expert node for Smoke Alarm diagnostics."""
    query = state['messages'][-1].content
    
    # Improved room extraction: Check for exact match or contains unique keywords
    rooms_to_check = []
    query_clean = re.sub(r'[^a-zA-Z0-9 ]', '', query.lower())
    
    # Generic terms that shouldn't trigger a match on their own
    STOP_WORDS = ["control", "room", "office", "zone", "changing", "area", "storage", "main"]
    
    for _, name in am.FLAT_MAPPINGS.items():
        target = name.lower()
        # 1. Check for exact full name match
        if target in query_clean:
            rooms_to_check.append(name)
            continue
            
        # 2. Check for unique keyword match (excluding generic stop words)
        target_keywords = [w for w in target.split() if len(w) > 3 and w not in STOP_WORDS]
        if any(kw in query_clean for kw in target_keywords):
            rooms_to_check.append(name)
            
    # Fallback to Canteen ONLY if definitely no room found but intent was smoke
    if not rooms_to_check:
        rooms_to_check.append("Canteen")
    
    outputs = []
    for room in rooms_to_check:
        logger.info(f"Triggering Smoke Pipeline for {room}...")
        report = analyze_smoke_incident(room)
        if isinstance(report, list):
            outputs.extend(report)
        else:
            outputs.append(report)
        
    return {"tool_outputs": outputs, "next_node": "root_cause"}

def root_cause_node(state: AgentState):
    """Reasoning node to identify patterns and root causes."""
    outputs = state.get("tool_outputs", [])
    # Filter for valid sensor dictionaries, ignore 'Error' strings
    valid_sensors = [o for o in outputs if isinstance(o, dict)]
    
    if not valid_sensors:
        return {"root_cause_analysis": "Diagnostic data unavailable for root cause analysis."}

    diagnostic_prompt = f"""
    You are 'The Investigator', an Industrial Root Cause Analyst.
    Review these sensor reports: {valid_sensors}

    Identify possible industrial root causes for any Warnings or Critical alerts.
    Look for patterns:
    - High Temp + Low Humi = Combustion/Fire risk.
    - Status 'remove' = Tampering or Hardware Detachment.
    - Low Voltage = Battery depletion or wiring corrosion.
    - High MSE without other flags = Environmental noise or sensor drift.

    Return a concise, professional Root Cause Analysis bulleted summary.
    """
    analysis = llm.invoke(diagnostic_prompt).content
    return {"root_cause_analysis": analysis}

def recommend_node(state: AgentState):
    """Advisory node to generate actionable industrial recommendations."""
    outputs = state.get("tool_outputs", [])
    root_cause = state.get("root_cause_analysis", "")
    valid_sensors = [o for o in outputs if isinstance(o, dict)]
    
    if not valid_sensors:
        return {"recommendations": "Verify sensor connection and power supply."}

    # If all sensors are Normal, keep recommendations concise to avoid 'alert fatigue'
    has_issues = any(s.get("status") != "Normal" for s in valid_sensors)
    if not has_issues:
        return {"recommendations": "System healthy. No immediate action required. Continue routine monitoring as per SOP."}

    recommend_prompt = f"""
    You are 'The Safety Advisor'.
    Status: {valid_sensors}
    Inferred Cause: {root_cause}

    Provide 3-4 actionable industrial recommendations. 
    Categorize them as 'Immediate Action' or 'Preventative Maintenance'.
    Be specific (e.g., 'Dispatch electrician', 'Inspect ventilation', 'Replace sensor003').
    """
    recs = llm.invoke(recommend_prompt).content
    return {"recommendations": recs}

# --- Graph Construction ---
workflow = StateGraph(AgentState)

workflow.add_node("supervisor", supervisor_node)
workflow.add_node("smoke_expert", smoke_expert_node)
workflow.add_node("root_cause", root_cause_node)
workflow.add_node("recommend", recommend_node)

workflow.set_entry_point("supervisor")

workflow.add_conditional_edges(
    "supervisor",
    lambda x: x["next_node"],
    {
        "smoke_expert": "smoke_expert",
        "FINISH": END
    }
)

workflow.add_edge("smoke_expert", "root_cause")
workflow.add_edge("root_cause", "recommend")
workflow.add_edge("recommend", END)

graph = workflow.compile()

# --- API ENDPOINTS ---

@app.post("/api/chat")
async def chat_handler(request: ChatRequest):
    """Unified Entry Point for the Multi-Agent System."""
    logger.info(f"Industrial Data Pipeline triggered: '{request.message}'")
    try:
        initial_state = {
            "messages": [HumanMessage(content=request.message)],
            "next_node": "",
            "tool_outputs": [],
            "root_cause_analysis": "",
            "recommendations": "",
            "final_response": ""
        }
        
        # Execute the Graph
        result = graph.invoke(initial_state)
        tool_outputs = result.get("tool_outputs", [])
        
        # Synthesize final response using Groq
        if tool_outputs:
            is_incident = any(
                isinstance(o, dict) and o.get("status") == "incident" 
                for o in tool_outputs
            )
            show_tech = is_incident or any(x in request.message.lower() for x in ["incident reading", "mse", "threshold", "technical"])
            
            root_cause = result.get("root_cause_analysis", "")
            recommendations = result.get("recommendations", "")
            
            summary_prompt = f"""
            You are 'The Foreman', an Industrial Multi-Agent Supervisor. 
            Original Query: "{request.message}"
            
            INDUSTRIAL DIAGNOSTICS:
            - Tool Data: {tool_outputs}
            - Root Cause Analysis (from Investigator): {root_cause}
            - Safety Recommendations (from Advisor): {recommendations}
            
            DIAGNOSTIC RULES:
            1. **DATA VISIBILITY**: Include the sensor readings bullet points.
            2. **STRUCTURE**: Use bold headers: ### Diagnostic Summary, ### Root Cause Analysis, ### Foreman's Recommendations.
            3. **STATUS**: Use 🔴 **CRITICAL**, 🟡 **WARNING**, 🟢 **OPERATIONAL**, or ⚪ **NO DATA AVAILABLE**.
            4. **TECHNICAL**: {'Include the MSE and Threshold clearly.' if show_tech else 'Hide technical MSE values.'}
            5. Integrate the investigator's findings and the advisor's actions seamlessly.
            """
            final_response = llm.invoke(summary_prompt).content
        else:
            final_response = "I am 'The Foreman'. I can help you monitor Smoke Alarms. Which room should I check for you?"
            
        return {
            "reply": final_response,
            "data": tool_outputs[0] if len(tool_outputs) == 1 else {"multi_report": tool_outputs}
        }
    except Exception as e:
        logger.error(f"Graph execution failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
