from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import gradio as gr
import datetime

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilgpt2")

# Initialize chat history
chat_log = []

# Basic symptom keyword matcher
symptom_keywords = {
    "fever": "You might have a fever. Stay hydrated and rest. If it persists, consult a doctor.",
    "cough": "It could be a common cold. Try warm fluids and rest. If it worsens, seek medical advice.",
    "headache": "Consider resting, staying hydrated, and avoiding screen time. If severe, consult a doctor.",
    "stomach pain": "This might be indigestion. Try a light meal and plenty of fluids."
}

# Function to generate text response
def generate_response(prompt):
    inputs = tokenizer(prompt, return_tensors="pt", padding=True)
    outputs = model.generate(**inputs, max_length=200, pad_token_id=tokenizer.eos_token_id)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response


# Health assistant with symptom checker
def health_bot_response(user_input):
    # Log input
    chat_log.append({"time": datetime.datetime.now(), "user": user_input})

    # Check for symptom match
    for keyword, advice in symptom_keywords.items():
        if keyword in user_input.lower():
            response = advice
            break
    else:
        # No keyword match, use LLM
        instruction = (
            "You are a helpful health support assistant. "
            "Give answers using general health knowledge. "
            "Do not diagnose or prescribe. Be supportive and friendly.\n\n"
            "User: " + user_input + "\nAssistant:"
        )
        response = generate_response(instruction)

    # Log response
    chat_log.append({"time": datetime.datetime.now(), "bot": response})
    return response

# Gradio UI function
def chat_interface(user_input):
    response = health_bot_response(user_input)
    return response

# Launch Gradio Interface
demo = gr.Interface(fn=chat_interface,
                    inputs=gr.Textbox(lines=2, placeholder="Enter your health query here..."),
                    outputs="text",
                    title="Health Support Chatbot",
                    description="Ask health-related questions. The assistant provides general guidance, not diagnosis.")

demo.launch(share=True)

