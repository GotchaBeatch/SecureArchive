import gradio as gr #Owned by HuggingFace, allows you to build quick chat demos in 2 lines of code, but not customizable and deployment ready like FastAPI/Flask.
from agent import create_agent

try:
    agent_executor = create_agent()
    print("Agent initialized successfully.")
except Exception as e:
    print(f"Failed to initialize agent: {e}")
    agent_executor = None

def chat(message, history):
    if agent_executor is None:
        return "Agent not initialized. Please check the server logs."
    
    chat_history = ""
    for human, ai in history:
        chat_history += f"Human: {human}\nAI: {ai}\n"
    
    try:
        response = agent_executor.invoke(
            {"input": message, "chat_history": chat_history}
        )
        return response['output']
    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    demo = gr.ChatInterface(
        fn=chat,
        title="SecureArchive: AI Research Assistant",
        description="A private, autonomous knowledge portal for internal documentation. Data is processed locally and never leaves the network."
    )
    demo.launch(server_name="0.0.0.0", server_port=7860)
