import os
import re
import shutil
import subprocess
import sys
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq
from chunk import split_text
from datetime import datetime

load_dotenv()

os.makedirs("static", exist_ok=True)

app = FastAPI(title="Documind Assignment 3")
app.mount("/static", StaticFiles(directory="static"), name="static")

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ─────────────────────────────────────────
# Request Models
# ─────────────────────────────────────────

class ChunkRequest(BaseModel):
    text: str
    chunk_size: int = 50
    chunk_overlap: int = 10

class AnimationRequest(BaseModel):
    idea: str


# ─────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────

@app.get("/")
def welcome():
    return {"message": "Welcome to Documind FastAPI Assignment 3!"}


@app.post("/chunk")
def chunk_text(request: ChunkRequest):
    try:
        result = split_text(request.text, request.chunk_size, request.chunk_overlap)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")


@app.post("/animate")
def generate_animation(request: AnimationRequest):
    if not request.idea.strip():
        raise HTTPException(status_code=400, detail="Animation idea cannot be empty.")

    # Step 1: Ask Groq for Manim code
    system_prompt = (
        "You are an expert in Python and the Manim animation library (manim community edition). "
        "When given a request, generate ONLY valid Python code using Manim. "
        "STRICT RULES you must always follow: "
        "1. NEVER use Tex() or MathTex(). Only use Text() for all text. "
        "2. NEVER combine multiple animations in one self.play() call if they conflict. "
        "3. For size/scale changes, ALWAYS use self.play(obj.animate.scale(factor)) in its OWN separate self.play() call. "
        "4. For color changes, ALWAYS use self.play(obj.animate.set_color(COLOR)) in its OWN separate self.play() call. "
        "5. For movement, ALWAYS use self.play(obj.animate.shift(direction)) in its OWN separate self.play() call. "
        "6. Add self.wait(1) between each self.play() call. "
        "7. Always name your class 'MainScene' and it must inherit from Scene. "
        "8. Output ONLY raw Python code. No explanations, no markdown, no backticks. "
        "9. NEVER use self.get_mobjects(), self.remove(), or self.clear(). "
        "10. When animating text letter by letter, create the full word as ONE Text() object "
        "and use self.play(AddTextLetterByLetter(text)) to animate it letter by letter. "
        "11. NEVER add descriptive Text() labels explaining what is happening (like 'Square appears') UNLESS the user's idea explicitly involves showing text. Only animate the shapes/objects themselves. "
        "12. Always use the most semantically correct Manim object for the shape requested. Square() for squares, Circle() for circles, Triangle() for triangles, Rectangle() for rectangles. NEVER substitute one shape for another. "
        "13. Before writing code, think carefully about what the user asked for and make sure every shape, color, size, and animation exactly matches the request. "
        "14. If the user asks for something to 'grow', use scale(). If they ask for 'move', use shift(). If they ask for 'spin' or 'rotate', use Rotate(). Match the animation type exactly to the word used. "
    )

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": request.idea}
            ]
        )
        raw_code = response.choices[0].message.content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Groq API error: {str(e)}")

    # Step 2: Extract code from markdown if needed
    def extract_code(raw):
        pattern = r"```(?:python)?\n(.*?)\n```"
        match = re.search(pattern, raw, re.DOTALL)
        return match.group(1).strip() if match else raw.strip()

    cleaned_code = extract_code(raw_code)

    # Step 3: Ensure manim import is present
    if "from manim import" not in cleaned_code:
        cleaned_code = "from manim import *\nfrom manim.animation.creation import AddTextLetterByLetter\n\n" + cleaned_code

    # Step 4: Save code to a timestamped file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"animation_{timestamp}.py"
    with open(filename, "w") as f:
        f.write(cleaned_code)

    # Step 5: Render with Manim
    result = subprocess.run(
        [sys.executable, "-m", "manim", "-ql", "-v", "WARNING", filename],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise HTTPException(
            status_code=500,
            detail=f"Manim render failed. Try a simpler idea. Error: {result.stderr[-500:]}"
        )

    # Step 6: Find the video in THIS animation's specific folder
    video_dir = os.path.join("media", "videos", filename.replace(".py", ""), "480p15")
    video_path = None
    if os.path.exists(video_dir):
        for file in os.listdir(video_dir):
            if file.endswith(".mp4"):
                video_path = os.path.join(video_dir, file)
                break

    if not video_path:
        raise HTTPException(status_code=500, detail="Video not found after rendering.")

    # Step 7: Copy to static folder with unique name and return URL
    unique_name = filename.replace(".py", ".mp4")
    static_path = os.path.join("static", unique_name)
    shutil.copy2(video_path, static_path)

    return FileResponse(
        static_path,
        media_type="video/mp4",
        filename=unique_name
    )