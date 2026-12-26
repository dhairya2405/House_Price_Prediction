# from fastapi import FastAPI
# import pandas as pd
# from pydantic import BaseModel, Field
# import joblib
# from fastapi.middleware.cors import CORSMiddleware
# from pathlib import Path

# app = FastAPI()

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# COLUMNS = ["latitude", "longitude", "price", "minimum_nights",
#     "number_of_reviews", "reviews_per_month",
#     "calculated_host_listings_count", "availability_365",
#     "neighbourhood_group", "neighbourhood",]

# BASE_DIR = Path(__file__).resolve().parent

# MODEL_PATH = BASE_DIR / "Model_Pipeline.pkl"

# model = joblib.load(MODEL_PATH)

# #Pydantic Model = the input validation
# class Features(BaseModel):
#     latitude: float = Field(..., ge=-90, le=90, description="Latitude coordinate")
#     longitude: float = Field(..., ge=-180, le=180, description="Longitude coordinate")
#     price: float = Field(..., gt=0, description="Price per night, must be positive")
#     minimum_nights: int = Field(..., ge=1, le=365, description="Minimum nights required for booking")
#     number_of_reviews: int = Field(..., ge=0, description="Total number of reviews")
#     reviews_per_month: float = Field(..., ge=0, description="Average reviews per month")
#     calculated_host_listings_count: int = Field(..., ge=0, description="Number of listings by this host")
#     availability_365: int = Field(..., ge=0, le=365, description="Days available out of 365")
#     neighbourhood_group: str = Field(..., min_length=1, description="Borough or neighbourhood group")
#     neighbourhood: str = Field(..., min_length=1, description="Specific neighbourhood name")


# @app.get('/')
# def greet():
#     return "Hello Guyss"


# @app.post('/predict')
# def predict(features: Features):
#     # Create a DataFrame from the input features
#     row = pd.DataFrame([features.model_dump()], columns=COLUMNS)
#     prediction  = model.predict(row)
#     probability = model.predict_proba(row)

#     return {
#         "Predicted_room_type": prediction[0],
#         "Probability": probability.tolist()[0]}

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from pathlib import Path
import pandas as pd
from pydantic import BaseModel, Field
import joblib


# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "Model_Pipeline.pkl"


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI()


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# FEATURE COLUMNS
# --------------------------------------------------

COLUMNS = [
    "latitude",
    "longitude",
    "price",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
    "neighbourhood_group",
    "neighbourhood"
]


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

class Features(BaseModel):

    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)

    price: float = Field(..., gt=0)

    minimum_nights: int = Field(..., ge=1, le=365)

    number_of_reviews: int = Field(..., ge=0)

    reviews_per_month: float = Field(..., ge=0)

    calculated_host_listings_count: int = Field(..., ge=0)

    availability_365: int = Field(..., ge=0, le=365)

    neighbourhood_group: str = Field(..., min_length=1)

    neighbourhood: str = Field(..., min_length=1)


# --------------------------------------------------
# FRONTEND ROUTE
# --------------------------------------------------

@app.get("/")
def home():

    return FileResponse(BASE_DIR / "index.html")


@app.get("/style.css")
def get_css():

    return FileResponse(BASE_DIR / "style.css", media_type="text/css")


@app.get("/script.js")
def get_javascript():

    return FileResponse(
        BASE_DIR / "script.js",
        media_type="application/javascript"
    )


# --------------------------------------------------
# API HOME ROUTE
# --------------------------------------------------

@app.get("/api/health")
def health():

    return {"message": "Hello Guyss", "status": "API is running"}


# --------------------------------------------------
# PREDICTION API
# --------------------------------------------------

@app.post("/predict")
def predict(features: Features):

    row = pd.DataFrame(
        [features.model_dump()],
        columns=COLUMNS
    )

    prediction = model.predict(row)

    probability = model.predict_proba(row)

    return {
        "Predicted_room_type": prediction[0],
        "Probability": probability.tolist()[0]
    }
