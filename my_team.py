import os
from crewai import Agent, Task, Crew, Process
from crewai import LLM, Agent
from crewai.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun

print("1st step load LLM")
# 1. Setup API Keys
# Tip: Use environment variables for security
os.environ["GOOGLE_API_KEY"] = ""
os.environ["api_key"] = ""

llm = LLM(
    model="gemini/gemini-1.5-flash",
    verbose=True,
    temperature=0.4,
    google_api_key=os.environ["GOOGLE_API_KEY"]
)

# Brain LLM (Groq Llama 3.1 70B - Best for Reasoning/Management)
manager_llm = LLM(
    model="groq/llama-3.3-70b-versatile", 
    groq_api_key=os.environ["api_key"]
)

print("Define the Tools")
# 2. Define the Tools
search_engine = DuckDuckGoSearchRun()

# Wrap it in a CrewAI tool decorator to add caching and stability
@tool("WebSearch")
def search_tool(query: str):
    """Useful to search the internet about any topic and return relevant results."""
    return search_engine.run(query)
print("Define the Agents")
# 3. Define the Agents
web_searcher = Agent(
    role='Web Search Specialist',
    goal='Find the latest and most relevant information on {task_description}',
    backstory='You are an expert at navigating the web, deep-web searching and finding high-quality sources quickly.',
    tools=[search_tool],
    llm=llm,
    allow_delegation=False,
    verbose=True
)

researcher = Agent(
    role='Lead Researcher',
    goal='Synthesize raw data into a deep, structured report and meaningful insights',
    backstory='You are a PhD-level researcher who can find connections between disparate pieces of information and also who finds the "why" behind the data',
    llm=llm,
    allow_delegation=False,
    verbose=True
)

personal_assistant = Agent(
    role='Executive PA',
    goal='Organize the final output into actionable steps and manage personal scheduling/reminders and manage communication style.',
    backstory='You are the ultimate organizer. A perfectionist in document formatting and professional tone . You take complex info and make it useful for a busy executive.',
    llm=llm,
    allow_delegation=False,
    verbose=True
)

# The Manager Agent
# In CrewAI, we can specify a manager_llm to handle delegation automatically
manager = Agent(
    role='Operations Manager',
    goal='Oversee the project from start to finish. Divide tasks, assign them, and review all work.',
    backstory="""You are a strict but fair Chief Operating Officer. 
    Your job is to take a high-level goal, break it into small tasks for your team, 
    and ensure the output is perfect. You NEVER accept mediocre work. 
    If an agent provides a brief or low-quality response, you MUST ask them to expand or correct it.""",
    allow_delegation=True,
    llm=llm,
    verbose=True
)

# 4. Define the Process
def run_my_ai_team(my_task_description):
    main_task = Task(
        description=my_task_description,
        expected_output="A comprehensive, verified, and professionally formatted final report.",
        # agent=manager  <-- REMOVED THIS
    )

    # Assemble the Crew
    crew = Crew(
        agents=[web_searcher, researcher, personal_assistant],
        tasks=[main_task],
        manager_agent=manager, # Your custom manager is assigned here
        process=Process.hierarchical,
        verbose=True,
        max_rpm=2
    )
    return crew.kickoff()

# 5. EXECUTE
if __name__ == "__main__":
    print("### WELCOME TO YOUR AI AGENT TEAM ###")
    user_input = input("What task should the team perform? ")
    result = run_my_ai_team(user_input)
    print("\n\n########################")
    print("## FINAL RESULT ##")
    print(result)