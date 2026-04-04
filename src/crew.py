import os
from dotenv import load_dotenv
import yfinance as yf
from crewai import Agent, Task, Crew, Process, LLM # <--- Added LLM import
from crewai.project import CrewBase, agent, crew, task
from crewai.tools import tool
from pydantic import BaseModel

load_dotenv()

# --- 1. DEFINE THE JSON STRUCTURE ---
class TradeRecommendation(BaseModel):
    decision: str
    entry_price: float
    exit_target: float
    stop_loss: float
    hold_duration: str
    confidence_score: int
    reasoning: str

# --- THE DATA TOOL ---
@tool("stock_data_tool")
def stock_data_tool(symbol: str):
    """Fetches the last 30 days of OHLCV data for a given stock symbol to analyze trends."""
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1mo")
        if hist.empty:
            return "Error: No data found for this symbol."
        return hist.to_json()
    except Exception as e:
        return f"Error: {str(e)}"

@CrewBase
class SwingTradingCrew():
    agents_config = 'config/agents.yaml'
    tasks_config = 'config/tasks.yaml'

    def __init__(self):
        # Meticulous Wrap: Using CrewAI's native LLM wrapper for DeepSeek
        # This satisfies the Pydantic validation error you are seeing.
        self.deepseek_llm = LLM(
            model="deepseek/deepseek-chat",
            base_url="https://api.deepseek.com",
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            temperature=0.1
        )

        # Local Ollama 7B for the Strategist
        self.local_llm = "ollama/qwen2.5-coder:7b"

    @agent
    def data_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config['data_analyst'],
            tools=[stock_data_tool],
            llm=self.deepseek_llm, 
            verbose=True,
            allow_delegation=False
        )

    @agent
    def sentiment_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config['sentiment_analyst'],
            llm=self.deepseek_llm,
            verbose=True,
            allow_delegation=False
        )

    @agent
    def trading_strategist(self) -> Agent:
        return Agent(
            config=self.agents_config['trading_strategist'],
            llm=self.local_llm,
            verbose=True,
            allow_delegation=True
        )

    @task
    def technical_analysis_task(self) -> Task:
        return Task(config=self.tasks_config['technical_analysis_task'])

    @task
    def sentiment_analysis_task(self) -> Task:
        return Task(config=self.tasks_config['sentiment_analysis_task'])

    @task
    def final_recommendation_task(self) -> Task:
        return Task(
            config=self.tasks_config['final_recommendation_task'],
            output_json=TradeRecommendation,
            output_file='output/latest_trade.json'
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True
        )