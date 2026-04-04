from dotenv import load_dotenv
from crew import SwingTradingCrew

load_dotenv()

def run():
    crew_instance = SwingTradingCrew()
    inputs = {'stock_symbol': 'TCS'}
    
    try:
        result = crew_instance.crew().kickoff(inputs=inputs)
        print("\n[SUCCESS] Analysis Complete!")
        print(result)
    finally:
        crew_instance.cleanup() # Stops the progress bar gracefully

if __name__ == "__main__":
    run()