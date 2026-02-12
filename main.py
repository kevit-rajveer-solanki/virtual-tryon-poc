# --- Setup Instructions ---
#
# This application is a FastAPI backend with a static frontend that implements a two-stage
# image pipeline using Google Cloud Vertex AI for Virtual Try-On and Image Editing.
#
# Prerequisites:
# - Python 3.8+
# - A Google Cloud Project with Vertex AI API enabled.
# - A Google Cloud service account key file with permissions to access Vertex AI.
#
# Steps to set up and run:
#
# 1.  **Set Environment Variables:**
#     Export the following environment variables in your terminal before running the app.
#     Replace placeholders with your actual values.
#
#     export GOOGLE_APPLICATION_CREDENTIALS="/path/to/your/service-account.json"
#     export GCP_PROJECT_ID="your-gcp-project-id"
#     export GCP_REGION="us-central1" # e.g., "us-central1", "europe-west4"
#
#     Example:
#     export GOOGLE_APPLICATION_CREDENTIALS="/home/user/my-gcp-key.json"
#     export GCP_PROJECT_ID="my-vertex-ai-project"
#     export GCP_REGION="us-central1"
#
# 2.  **Create a Python Virtual Environment (Recommended):**
#     python3 -m venv .venv
#     source .venv/bin/activate
#
# 3.  **Install Dependencies:**
#     pip install fastapi uvicorn google-auth httpx python-multipart Pillow
#
# 4.  **Run the Application:**
#     uvicorn main:app --host 0.0.0.0 --port 8000 --reload
#
# 5.  **Access the Frontend:**
#     Open your web browser and navigate to http://localhost:8000
#
# --- End Setup Instructions ---


import os
import base64
import json
import logging
from typing import Optional

import httpx # Used for async HTTP requests
from PIL import Image # Used for creating default background image

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google.auth.transport.requests import Request
from google.oauth2 import service_account

# --- Environment Variables ---
# Instructions:
# 1. Ensure you have a Google Cloud service account JSON key file.
# 2. Set the following environment variables:
#    export GOOGLE_APPLICATION_CREDENTIALS="/path/to/your/service-account.json"
#    export GCP_PROJECT_ID="your-gcp-project-id"
#    export GCP_REGION="us-central1" # or your preferred region, e.g., "europe-west4"

GOOGLE_APPLICATION_CREDENTIALS = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
GCP_REGION = os.getenv("GCP_REGION")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

if not GOOGLE_APPLICATION_CREDENTIALS or not GCP_PROJECT_ID or not GCP_REGION:
    logger.error(
        "Missing one or more required environment variables: "
        "GOOGLE_APPLICATION_CREDENTIALS, GCP_PROJECT_ID, GCP_REGION"
    )
    raise ValueError(
        "Please set GOOGLE_APPLICATION_CREDENTIALS, GCP_PROJECT_ID, and GCP_REGION "
        "environment variables before running the application."
    )

# --- FastAPI App Setup ---
app = FastAPI(
    title="Virtual Try-On & Image Editing Pipeline",
    description="Backend for a two-stage image pipeline using Google Cloud Vertex AI.",
    version="1.0.0",
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# --- Authentication Helper ---
cached_credentials = None

async def get_gcp_access_token():
    """
    Loads service account credentials from the GOOGLE_APPLICATION_CREDENTIALS path
    and obtains an OAuth 2.0 access token.
    The token is cached and refreshed automatically.
    """
    global cached_credentials
    try:
        if cached_credentials is None:
            cached_credentials = service_account.Credentials.from_service_account_file(
                GOOGLE_APPLICATION_CREDENTIALS,
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
        
        if not cached_credentials.valid:
            logger.info("Refreshing Google Cloud access token...")
            cached_credentials.refresh(Request())
        
        return cached_credentials.token
    except Exception as e:
        logger.error(f"Error getting GCP access token: {e}")
        raise HTTPException(status_code=500, detail=f"Authentication error: {e}")

# --- Vertex AI API Call Helpers ---

async def call_vertex_ai_api(model_name: str, instance: dict, parameters: dict) -> dict:
    """
    Generic helper to call Vertex AI Prediction API.
    """
    access_token = await get_gcp_access_token()
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json; charset=utf-8"
    }
    
    url = (
        f"https://{GCP_REGION}-aiplatform.googleapis.com/v1/projects/"
        f"{GCP_PROJECT_ID}/locations/{GCP_REGION}/publishers/google/models/"
        f"{model_name}:predict"
    )

    payload = {"instances": [instance], "parameters": parameters}

    logger.info(f"Calling Vertex AI model: {model_name} at {url}")
    logger.debug(f"Payload: {json.dumps(payload, indent=2)}")

    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(url, headers=headers, json=payload, timeout=300.0) # Increased timeout
            response.raise_for_status() # Raise an exception for 4xx or 5xx status codes
            return response.json()
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP Status Error for {model_name}: {e.response.status_code} - {e.response.text}")
            raise HTTPException(status_code=e.response.status_code, detail=f"Vertex AI API error for {model_name}: {e.response.text}")
        except httpx.RequestError as e:
            logger.error(f"Request Error for {model_name}: {e}")
            raise HTTPException(status_code=500, detail=f"Vertex AI API request failed for {model_name}: {e}")

async def virtual_try_on(person_image_bytes: bytes, product_image_bytes: bytes) -> dict:
    """
    Calls the Vertex AI Virtual Try-On API (virtual-try-on-001) with the strictly required schema.
    Returns the base try-on image as a base64 string.
    """
    # Step 3: Validate File Reading
    if not person_image_bytes:
        logger.error("Person image file is empty or missing.")
        raise HTTPException(status_code=400, detail="Person image file is empty.")
    if not product_image_bytes:
        logger.error("Product image file is empty or missing.")
        raise HTTPException(status_code=400, detail="Product image file is empty.")

    person_base64 = base64.b64encode(person_image_bytes).decode("utf-8")
    product_base64 = base64.b64encode(product_image_bytes).decode("utf-8")

    # Step 2: Validate Base64 Encoding
    logger.debug(f"Length of person_b64: {len(person_base64)} characters")
    logger.debug(f"Length of product_b64: {len(product_base64)} characters")
    if len(person_base64) < 1000:
        logger.warning("Person image base64 string is less than 1000 characters. May indicate a small or invalid image.")
    if len(product_base64) < 1000:
        logger.warning("Product image base64 string is less than 1000 characters. May indicate a small or invalid image.")

    # Step 1: Strictly Follow Required Schema
    instance = {
        "personImage": {
            "image": {
                "bytesBase64Encoded": person_base64
            }
        },
        "productImages": [
            {
                "image": {
                    "bytesBase64Encoded": product_base64
                }
            }
        ]
    }

    # Step 1 & 6: No "parameters" block for now. No background logic in this function.
    parameters = {}

    # Step 4: Add Debug Logging before API call
    model_name = "virtual-try-on-001"
    url_endpoint = (
        f"https://{GCP_REGION}-aiplatform.googleapis.com/v1/projects/"
        f"{GCP_PROJECT_ID}/locations/{GCP_REGION}/publishers/google/models/"
        f"{model_name}:predict"
    )
    logger.debug(f"Calling endpoint: {url_endpoint}")
    logger.debug(f"Payload keys: {list(instance.keys())}")
    logger.debug(f"Length of productImages array: {len(instance['productImages'])}")

    try:
        response_json = await call_vertex_ai_api(
            model_name, instance, parameters
        )

        # Expecting the result to be in 'predictions' and contain 'try_on_image'
        # Output format should also use "bytesBase64Encoded" for consistency based on input.
        if response_json and "predictions" in response_json and len(response_json["predictions"]) > 0:
            prediction = response_json["predictions"][0]
            
            if "bytesBase64Encoded" in prediction:
                generated_image_b64 = prediction["bytesBase64Encoded"]
                mime_type = prediction.get("mimeType", "image/png") # Safely extract mimeType

                return {
                    "image_base64": generated_image_b64,
                    "mime_type": mime_type
                }
            else:
                logger.error(f"Vertex AI response structure unexpected: 'bytesBase64Encoded' key not found. Full prediction: {prediction}")
                raise ValueError("'bytesBase64Encoded' key not found in Virtual Try-On response.")
        else:
            logger.error(f"Invalid or empty response from Virtual Try-On API: {response_json}")
            raise ValueError("Invalid or empty response from Virtual Try-On API.")
    except Exception as e:
        logger.error(f"Error during virtual try-on: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Virtual try-on failed: {e}")

async def imagen_image_editing(base_image_base64: str, background_bytes: bytes, prompt: str) -> dict:
    background_base64 = base64.b64encode(background_bytes).decode("utf-8")

    instance = {
        "prompt": prompt,
        "image": {
            "bytesBase64Encoded": base_image_base64
        },
        "contextImages": [
            {
                "bytesBase64Encoded": background_base64
            }
        ]
    }

    parameters = {
        "sampleCount": 1
    }

    response_json = await call_vertex_ai_api(
        "imagen-3.0-capability-001",
        instance,
        parameters
    )

    try:
        prediction = response_json["predictions"][0]
        generated_image_b64 = prediction["bytesBase64Encoded"]
        mime_type = prediction.get("mimeType", "image/png")

        return {
            "final_image_base64": generated_image_b64,
            "mime_type": mime_type
        }

    except (KeyError, IndexError):
        print("Full Imagen response:", response_json)
        raise ValueError("Unexpected Imagen response structure.")

# --- API Endpoints ---

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """
    Serves the static index.html file.
    """
    # Assuming index.html is directly in the 'static' directory
    try:
        with open("static/index.html", "r") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="index.html not found in static directory.")

@app.post("/generate")
async def generate_image(
    person: UploadFile = File(...),
    product: UploadFile = File(...),
    background: Optional[UploadFile] = File(None),
    # prompt: Optional[str] = Form("Place the subject wearing the outfit into the background image with realistic lighting and shadows, preserving the face identity and clothing details, in a high-quality editorial style."),
):
    """
    Performs a two-stage image pipeline: Virtual Try-On followed by Imagen Image Editing.
    """
    # Default prompt for Imagen editing
    imagen_prompt = "Place the subject wearing the outfit into the background image with realistic lighting and shadows, preserving the face identity and clothing details, in a high-quality editorial style."

    try:
        person_bytes = await person.read()
        product_bytes = await product.read()
        
        # Stage A: Virtual Try-On
        logger.info("Starting Virtual Try-On (Stage A)...")
        try_on_result = await virtual_try_on(person_bytes, product_bytes)
        try_on_image_base64 = try_on_result["image_base64"]
        logger.info("Virtual Try-On (Stage A) completed.")

        # Stage B: Imagen Image Editing / Background Composition
        logger.info("Starting Imagen Image Editing (Stage B)...")
        if not background:
            raise HTTPException(status_code=400, detail="Background image is required for editing stage.")

        background_bytes = await background.read()

        final_result = await imagen_image_editing(
            try_on_image_base64,
            background_bytes,
            imagen_prompt
        )

        logger.info("Imagen Image Editing (Stage B) completed.")

        return JSONResponse(content=final_result)

    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Unhandled error in /generate: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

if __name__ == "__main__":
    import uvicorn
    # Make sure to install uvicorn: pip install uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
