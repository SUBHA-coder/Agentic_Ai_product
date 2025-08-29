# main.py
import os
from dotenv import load_dotenv
from typing import List, Dict
from crewai import Agent, Task, Crew, Process
from crewai_tools import TavilySearchTool
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException

# --- Load environment variables ---
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
tavily_api_key = os.getenv("TAVILY_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found. Please set it in your .env file.")
if not tavily_api_key:
    raise ValueError("TAVILY_API_KEY not found. Please set it in your .env file.")

# --- Define the FastAPI app and Pydantic model ---
app = FastAPI()
class ResearchRequest(BaseModel):
    topic: str

# --- Initialize the Tavily search tool ---
tavily_tool = TavilySearchTool()

# --- Define the LLM for the Agents ---
# CrewAI and LiteLLM can handle LLM setup with a string identifier
# No need to import ChatGroq or initialize it separately
groq_llm = "groq/llama3-70b-8192"

# --- Define the Agents and their roles ---

# 1. Research Agent
researcher = Agent(
    role='Senior Research Analyst',
    goal='Find and summarize the latest developments on a given topic.',
    backstory='You are an expert at gathering and synthesizing information from the web. You provide clear, concise, and relevant summaries.',
    tools=[tavily_tool],
    verbose=True,
    allow_delegation=False,
    llm=groq_llm, # <-- Pass the string identifier
)

# 2. Writer Agent
writer = Agent(
    role='Technical Content Writer',
    goal='Write a well-structured and engaging blog post based on research findings.',
    backstory='You are a master at transforming complex research data into easy-to-read articles that captivate the audience.',
    verbose=True,
    allow_delegation=False,
    llm=groq_llm, # <-- Pass the string identifier
)

# --- Define the Tasks for the Crew ---
research_task = Task(
    description=(
        "Search the web for the latest information on {topic}. "
        "Find key facts, recent breakthroughs, and important statistics. "
        "Create a detailed summary of your findings."
    ),
    expected_output="A comprehensive summary of the latest information on {topic}.",
    agent=researcher,
)

writing_task = Task(
    description=(
        "Using the research summary provided, write a 500-word blog post. "
        "The post should be engaging, well-structured, and easy for a general audience to understand. "
        "Include a catchy title, an introduction, key sections, and a conclusion."
    ),
    expected_output="A professionally written 500-word blog post based on the provided research summary.",
    agent=writer,
)

# --- Define the Crew and its process ---
research_crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    process=Process.sequential,
    verbose=True
)

# --- FastAPI Endpoint to run the Crew ---
@app.post("/research")
async def run_research_crew(request: ResearchRequest):
    """
    Endpoint to run the multi-agent crew to research a topic and write a blog post.
    """
    try:
        result = research_crew.kickoff(inputs={'topic': request.topic})
        
        return {
            "status": "success",
            "task_result": result,
            "agents_involved": ["researcher", "writer"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Simple root endpoint
@app.get("/")
async def read_root():
    return {"status": "Server is running. Send a POST request to /research to start the agent crew."}