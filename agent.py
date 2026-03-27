import os
from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_react_agent #New ReAct agent creation method, you provide the prompt (more flexible) and need to add chat memory if desired
from langchain_core.tools.retriever import create_retriever_tool
from langchain_core.prompts import PromptTemplate

from vector_store import get_vectorstore

VLLM_API_BASE = os.getenv("VLLM_API_BASE", "http://localhost:8000/v1")
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "EMPTY")
MODEL_NAME = os.getenv("MODEL_NAME", "cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit")

def create_agent():
    
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever()

    print("Vector store ready.")
    
    tool = create_retriever_tool(
        retriever,
        "search_corporate_archives",
        "Searches the secure internal document archives. Use this tool ONLY when you need to answer questions regarding internal policies, technical documentation, or proprietary corporate information."
    )
    tools = [tool]
    
    llm = ChatOpenAI(
        openai_api_base=VLLM_API_BASE,
        openai_api_key=VLLM_API_KEY,
        model_name=MODEL_NAME,
        temperature=0.6,
    )

    print(f"Connected to vLLM at {VLLM_API_BASE} with model {MODEL_NAME}.")
    
    template = \
        '''Answer the following questions as best you can. You have access to the following tools:

        {tools}

        Use the following format:

        Question: the input question you must answer
        Thought: you should always think about what to do
        Action: the action to take, should be one of [{tool_names}]
        Action Input: the input to the action
        Observation: the result of the action
        ... (this Thought/Action/Action Input/Observation can repeat N times)
        Thought: I now know the final answer
        Final Answer: the final answer to the original input question

        Previous conversation history:
        {chat_history}

        Question: {input}
        Thought:{agent_scratchpad}'''

    prompt = PromptTemplate.from_template(template)
    
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)
    
    return agent_executor

if __name__ == "__main__":
    try:
        print("Initializing AI Agent...")
        agent_executor = create_agent()
        print("Agent initialized. Type 'exit' to quit.")
        
        chat_history= ""
        while True:
            user_input = input("\nUser: ")
            if user_input.lower() in ["exit", "quit"]:
                break
            
            if not user_input.strip():
                continue

            try:
                response = agent_executor.invoke(
                    {"input": user_input, "chat_history": chat_history}
                )
                print(f"Agent: {response['output']}")

                chat_history += f"Human: {user_input}\nAI: {response['output']}\n"
            except Exception as e:
                print(f"Error during execution: {e}")
            
    except Exception as e:
        print(f"An error occurred during setup: {e}")
        print("Please ensure:")
        print("1. vLLM is running at the configured URL.")
        print("2. Documents are present in the 'documents' folder.")
