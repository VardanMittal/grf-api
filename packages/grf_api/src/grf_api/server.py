from fastapi import FastAPI
from grf_api.router import grf_router

app = FastAPI(title="GRF-API", version="0.1.0-day1")
app.include_router(grf_router)