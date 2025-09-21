from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.config import settings
from src.api import players, predictions, models

app = FastAPI(
    title="NFL Stats Predictor API",
    description="Machine Learning API for NFL player stats prediction",
    version="0.1.0",
    debug=settings.debug
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],  # React dev servers
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(players.router, prefix="/api", tags=["players"])
app.include_router(predictions.router, prefix="/api", tags=["predictions"])
app.include_router(models.router, prefix="/api", tags=["models"])


@app.get("/")
async def root():
    return {"message": "NFL Stats Predictor API", "version": "0.1.0"}


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=settings.debug)