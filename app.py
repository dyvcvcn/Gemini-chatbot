import streamlit as st
from google import genai

# 1. Page Configuration
st.set_page_config(
    page_title="AI Chatbot with Gemini",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Chatbot using Gemini API")
st.caption("A conversational assistant powered by the Interactions API and Gemini 3.6 Flash.")

# 2. Sidebar Configuration for API Key & System Instructions
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Enter your Gemini API Key:", type="password")
    
    st.markdown("---")
    st.subheader("Prompt Engineering")
    system_instruction = st.text_area(
        "System Instruction (Persona):",
        value="You are a helpful, witty, and concise AI assistant.",
        help="Defines how the chatbot should behave."
    )
    
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.session_state.interaction_id = None
        st.rerun()

# 3. Initialize UI History and Backend Conversation State
if "messages" not in st.session_state:
    st.session_state.messages = []

# The Interactions API tracks history via an ID, so we store it in the session state
if "interaction_id" not in st.session_state:
    st.session_state.interaction_id = None

# Display prior chat messages in the UI
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 4. Check API Key Validation
if not api_key:
    st.info("👈 Please enter your Gemini API key in the sidebar to activate the chat input.")
    st.stop()

try:
    # Initialize the official Google GenAI client
    client = genai.Client(api_key=api_key)
except Exception as e:
    st.error(f"Failed to initialize client: {e}")
    st.stop()

# 5. Handle User Input and Streaming Response
if prompt := st.chat_input("Type your message here..."):
    # Render the user's message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and stream the assistant's response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        new_interaction_id = None
        
        try:
            # Use the new Interactions API and current stable model
            stream = client.interactions.create(
                model="gemini-3.6-flash",
                input=prompt,
                system_instruction=system_instruction,
                previous_interaction_id=st.session_state.interaction_id,
                stream=True
            )
            
            # Read server-sent events (SSE) from the stream
            for event in stream:
                # Capture the backend interaction ID to preserve context for the next turn
                if getattr(event, "event_type", None) in ("interaction.created", "interaction.completed"):
                    if hasattr(event, "interaction") and hasattr(event.interaction, "id"):
                        new_interaction_id = event.interaction.id
                
                # Stream the text chunks dynamically
                if getattr(event, "event_type", None) == "step.delta":
                    if hasattr(event, "delta") and getattr(event.delta, "type", None) == "text":
                        text_chunk = getattr(event.delta, "text", "")
                        if text_chunk:
                            full_response += text_chunk
                            message_placeholder.markdown(full_response + "▌")
            
            message_placeholder.markdown(full_response)
            
            # Save the new ID for the next conversation turn
            if new_interaction_id:
                st.session_state.interaction_id = new_interaction_id
                
        except Exception as e:
            full_response = f"An error occurred: {e}"
            message_placeholder.error(full_response)

    # Append assistant response to UI history
    st.session_state.messages.append({"role": "assistant", "content": full_response})