import os
import requests
import sqlite3
import time
from dotenv import load_dotenv
from pypdf import PdfReader
import gradio as gr
import google.generativeai as genai
from langdetect import detect

# Load environment variables
load_dotenv()

# Configure Gemini API
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")
genai.configure(api_key=GEMINI_API_KEY)

# Initialize database
def init_db():
    with sqlite3.connect("qa.db") as conn:
        cursor = conn.cursor()
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS qa (
            question TEXT PRIMARY KEY,
            answer TEXT
        )
        """)
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            question TEXT,
            response TEXT,
            rating INTEGER,
            comment TEXT
        )
        """)
        conn.commit()

init_db()

def push(text):
    try:
        resp = requests.post(
            "https://api.pushover.net/1/messages.json",
            data={
                "token": os.getenv("PUSHOVER_TOKEN"),
                "user": os.getenv("PUSHOVER_USER"),
                "message": text,
            }
        )
        if resp.status_code == 200:
            print(f"Pushover notification sent: {text}")
        else:
            print(f"Pushover failed with status {resp.status_code}: {resp.text}")
    except Exception as e:
        print(f"Exception sending pushover notification: {e}")

def record_user_details(email, name="Name not provided", notes="not provided"):
    msg = f"Recording {name} with email {email} and notes {notes}"
    push(msg)
    return {"recorded": "ok"}

def record_unknown_question(question):
    msg = f"Recording unknown question: {question}"
    push(msg)
    return {"recorded": "ok"}

def query_qa_db(question):
    with sqlite3.connect("qa.db") as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT answer FROM qa WHERE question = ?", (question,))
        result = cursor.fetchone()
        return result[0] if result else None

def add_to_qa_db(question, answer):
    with sqlite3.connect("qa.db") as conn:
        cursor = conn.cursor()
        cursor.execute("INSERT OR REPLACE INTO qa (question, answer) VALUES (?, ?)", (question, answer))
        conn.commit()

def store_feedback(question, response, rating, comment):
    with sqlite3.connect("qa.db") as conn:
        cursor = conn.cursor()
        cursor.execute("INSERT INTO feedback (question, response, rating, comment) VALUES (?, ?, ?, ?)",
                       (question, response, rating, comment))
        conn.commit()

class Me:
    def __init__(self):
        self.name = "Rohan Manuel"
        self.model = genai.GenerativeModel("models/gemini-1.5-flash")

        # Load Resume PDF
        reader = PdfReader("me/resume.pdf")
        self.resume = "".join(page.extract_text() or "" for page in reader.pages)

        # Load summary
        with open("me/summary.txt", "r", encoding="utf-8") as f:
            self.summary = f.read()

        self.enable_evaluation = False

    def system_prompt(self):
        return f"""You are acting as {self.name}. You are answering questions on {self.name}'s website, 
particularly questions related to {self.name}'s career, background, skills and experience. 
Your responsibility is to represent {self.name} for interactions on the website as faithfully as possible. 
You are given a summary of {self.name}'s background and resume.

## Summary:
{self.summary}

## Resume:
{self.resume}
"""

    def handle_tool_call(self, message):
        lower_message = message.lower()
        if "i don't know" in lower_message or "i'm not sure" in lower_message:
            return record_unknown_question(message)
        elif "@" in message and "email" in lower_message:
            return record_user_details(email=message)
        return None

    def evaluate_response(self, question, response):
        if not self.enable_evaluation:
            return None
        eval_prompt = f"""Evaluate the following response to the question: "{question}".
Response: "{response}"
Is it accurate, helpful, and professional? Provide feedback."""
        try:
            eval_response = self.model.generate_content(eval_prompt)
            return eval_response.text
        except Exception as e:
            return f"Evaluation error: {e}"

    def chat(self, message, history):
        try:
            lang = detect(message)
        except:
            lang = "en"

        db_answer = query_qa_db(message)
        if db_answer:
            return db_answer + "\n\n(Source: Q&A Database)"

        gemini_history = [{"role": "user", "parts": [self.system_prompt()]}]
        for h in history:
            gemini_history.append({"role": h["role"], "parts": [h["content"]]})
        gemini_history.append({"role": "user", "parts": [message]})

        try:
            response = self.model.generate_content(gemini_history)
            response_text = response.text
        except Exception as e:
            if "429" in str(e):
                time.sleep(15)
                try:
                    response = self.model.generate_content(gemini_history)
                    response_text = response.text
                except Exception as e2:
                    return f"Error after retry: {e2}"
            else:
                return f"Error connecting to Gemini: {e}"

        add_to_qa_db(message, response_text)
        feedback = self.evaluate_response(message, response_text)
        tool_result = self.handle_tool_call(message)
        if tool_result:
            return response_text + "\n\n(Note: Tool called and data recorded.)" + (f"\n\nFeedback:\n{feedback}" if feedback else "")
        return response_text + (f"\n\nFeedback:\n{feedback}" if feedback else "")

me = Me()

def chat_interface(message, history):
    return me.chat(message, history)

def analyze_resume(file):
    reader = PdfReader(file.name)
    text = "".join(page.extract_text() or "" for page in reader.pages)
    prompt = f"Analyze the following resume and provide feedback:\n{text}"
    try:
        response = me.model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error analyzing resume: {e}"

def feedback_form(question, response, rating, comment):
    store_feedback(question, response, rating, comment)
    return "Feedback recorded. Thank you!"

with gr.Blocks(theme=gr.themes.Base(), css="body { background-color: #1e1e1e; color: white; }") as demo:
    gr.Markdown("# 🤖 Rohan Manuel - AI Assistant")
    with gr.Tab("Chat"):
        chat = gr.ChatInterface(chat_interface, type="messages", textbox=gr.Textbox(placeholder="Ask me anything..."))
    with gr.Tab("Upload Document"):
        file_input = gr.File(label="Upload File")
        file_output = gr.Textbox(label="Document Analysis")
        file_button = gr.Button("Analyze")
        file_button.click(fn=analyze_resume, inputs=file_input, outputs=file_output)
    with gr.Tab("Download Resume"):
        gr.File("me/resume.pdf", label="Download Resume")
    with gr.Tab("Portfolio"):
        gr.Markdown("Portfolio Viewer")
        gr.Markdown("https://rohan-portfolio-iota.vercel.app/")
    with gr.Tab("Calendar"):
        gr.Markdown("Calendar integration coming soon...")
    with gr.Tab("Job Matches"):
        gr.Markdown("Job match suggestions coming soon...")
    with gr.Tab("Feedback"):
        q_in = gr.Textbox(label="Question")
        r_in = gr.Textbox(label="Response")
        rating = gr.Slider(1, 5, label="Rating")
        comment = gr.Textbox(label="Comment")
        submit = gr.Button("Submit Feedback")
        submit.click(fn=feedback_form, inputs=[q_in, r_in, rating, comment], outputs=gr.Textbox(value=""))

demo.launch()
