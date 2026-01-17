# --- 1. PATCH PENTRU WINDOWS ---
import sys
import signal
if sys.platform.startswith("win"):
    if not hasattr(signal, "SIGHUP"):
        signal.SIGHUP = signal.SIGTERM

# --- 2. IMPORTURI ---
import os
from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, task, crew
from crewai_tools import SerperDevTool, FileWriterTool, FileReadTool
from dotenv import load_dotenv

load_dotenv()

# --- 3. CONFIGURARE CREIER (LLAMA 3.3 70B ) ---
api_key = os.environ.get("GROQ_API_KEY")
if not api_key:
    print(" ERROR: GROQ_API_KEY not found in .env")

# Folosim modelul mare (70B) pentru ca are limita de 12k tokeni
my_llm = LLM(
    model="groq/llama-3.3-70b-versatile",
    api_key=api_key,
    temperature=0.5
)

@CrewBase
class StartupTeamCrew():
    """StartupTeam crew"""
    
    agents_config = 'config/agents.yaml'
    tasks_config = 'config/tasks.yaml'

    # --- 4. TOOLS ---
    search_tool = SerperDevTool()
    file_writer = FileWriterTool()
    file_reader = FileReadTool()

    # --- 5. AGENTS ---
    @agent
    def product_manager(self) -> Agent:
        return Agent(config=self.agents_config['product_manager'], verbose=True, llm=my_llm)

    @agent
    def researcher(self) -> Agent:
        return Agent(config=self.agents_config['researcher'], tools=[self.search_tool], verbose=True, llm=my_llm)

    @agent
    def tech_lead(self) -> Agent:
        return Agent(config=self.agents_config['tech_lead'], verbose=True, llm=my_llm)

    @agent
    def marketing_specialist(self) -> Agent:
        return Agent(config=self.agents_config['marketing_specialist'], verbose=True, llm=my_llm)

    @agent
    def qa_analyst(self) -> Agent:
        return Agent(config=self.agents_config['qa_analyst'], tools=[self.file_writer, self.file_reader], verbose=True, llm=my_llm)

    # --- 6. TASKS ---
    @task
    def research_task(self) -> Task:
        return Task(config=self.tasks_config['research_task'])

    @task
    def tech_task(self) -> Task:
        return Task(config=self.tasks_config['tech_task'])

    @task
    def marketing_task(self) -> Task:
        return Task(config=self.tasks_config['marketing_task'])

    @task
    def file_save_task(self) -> Task:
        return Task(config=self.tasks_config['file_save_task'])

    # --- 7. CREW (CU LIMITATOR DE VITEZA) ---
    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=[
                self.product_manager(), self.researcher(), self.tech_lead(),
                self.marketing_specialist(), self.qa_analyst()
            ],
            tasks=[
                self.research_task(), self.tech_task(),
                self.marketing_task(), self.file_save_task()
            ],
            process=Process.sequential,
            verbose=True,
            max_rpm=3 
        )

if __name__ == "__main__":
    print("\n🚀 Starting AI Crew \n")
    StartupTeamCrew().crew().kickoff(inputs={'topic': 'AI Education'})

