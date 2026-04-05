import os
import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from crew import SwingTradingCrew

app = FastAPI(title="Swing Trading AI Backend")

# Enable CORS for React (Crucial!)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

class StockRequest(BaseModel):
    stock_symbol: str

@app.post("/analyze")
async def run_trading_crew(request: StockRequest):
    try:
        # Initialize your CrewBase class
        crew_obj = SwingTradingCrew()
        
        # Prepare inputs
        inputs = {'stock_symbol': request.stock_symbol}
        
        # Kickoff the crew
        # result.json_dict will automatically contain the TradeRecommendation structure
        result = crew_obj.crew().kickoff(inputs=inputs)

        # CrewAI 0.28+ stores the Pydantic output in .json_dict or .pydantic
        if result.json_dict:
            return {
                "status": "success",
                "symbol": request.stock_symbol,
                "recommendation": result.json_dict
            }
        
        # Fallback: Try to parse raw string if json_dict is missing
        return {
            "status": "success",
            "symbol": request.stock_symbol,
            "recommendation": json.loads(result.raw)
        }

    except Exception as e:
        print(f"Error during crew execution: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)