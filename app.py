import json
import streamlit as st
from ingestion import ContentIngestor
from fast_brain import FastBrainRAG

# ==========================================
# Page Configuration & UI Overrides
# ==========================================
st.set_page_config(page_title="Lumina | Smart Study Agent", page_icon="🧠", layout="wide")

hide_streamlit_tooltips = """
    <style>
    div[data-testid="InputInstructions"] { display: none !important; visibility: hidden !important; }
    </style>
"""
st.markdown(hide_streamlit_tooltips, unsafe_allow_html=True)

st.title("🧠 Lumina: Your Intelligent Study Agent")

# ==========================================
# Sidebar: Configuration & API Keys
# ==========================================
with st.sidebar:
    st.header("⚙️ Configuration")
    provider = st.selectbox("Select LLM Provider", ("Google Gemini", "OpenAI (ChatGPT)", "Anthropic (Claude)"))
    
    with st.form("api_config_form"):
        raw_api_key = st.text_input(f"Enter {provider} API Key", type="password")
        api_key = raw_api_key.strip()
        submitted = st.form_submit_button("Save Key & Connect")
    
    st.markdown("---")
    st.info("💡 Lumina uses your API key securely to process the content. It is not stored anywhere after your session ends.")

# ==========================================
# Main App Area
# ==========================================
if not api_key:
    st.warning(f"👈 Please enter your {provider} API key and click 'Save Key & Connect' to get started.")
    st.stop()

if provider == "Google Gemini" and not api_key.startswith("AIza"):
    st.error("⚠️ That doesn't look like a Google Gemini key. Gemini keys usually start with 'AIza'.")
    st.stop()
elif provider == "OpenAI (ChatGPT)" and not api_key.startswith("sk-"):
    st.error("⚠️ That doesn't look like an OpenAI key. OpenAI keys usually start with 'sk-'.")
    st.stop()

input_method = st.radio("Choose your study material source:", ("🔗 Paste a Link", "📂 Upload a File"), horizontal=True)
new_docs = None 

if input_method == "🔗 Paste a Link":
    url_input = st.text_input("Paste a link to a PDF, YouTube Video, or Article:")
    if url_input and st.button("Process Link"):
        with st.spinner("Extracting content from link..."):
            ingestor = ContentIngestor()
            new_docs = ingestor.extract_content(url_input)
            
elif input_method == "📂 Upload a File":
    uploaded_file = st.file_uploader("Upload a PDF, Text, or ZIP file", type=["pdf", "txt", "md", "csv", "zip"])
    if uploaded_file and st.button("Process File"):
        with st.spinner(f"Extracting content from {uploaded_file.name}..."):
            ingestor = ContentIngestor()
            new_docs = ingestor.extract_from_file(uploaded_file)

if new_docs:
    with st.spinner("Building Knowledge Base & Generating Summary..."):
        try:
            brain = FastBrainRAG(provider=provider, api_key=api_key)
            vector_db = brain.create_database(new_docs)
            summary = brain.generate_instant_summary(new_docs)
            
            st.session_state.docs = new_docs 
            st.session_state.brain = brain
            st.session_state.vector_db = vector_db
            st.session_state.summary = summary
            st.session_state.content_loaded = True
            
            # Clear previous chat/quiz history when new content is loaded
            st.session_state.messages = [] 
            st.session_state.quiz_data = None
            
        except Exception as e:
            st.error(f"Processing Error: {str(e)}")

# ==========================================
# Output Dashboard (Tabs)
# ==========================================
if st.session_state.get("content_loaded"):
    st.success("✨ Content processed and Knowledge Base built successfully!")
    
    tab1, tab2, tab3 = st.tabs(["📄 Summary", "📝 Quiz", "💬 Chat"])
    
    with tab1:
        st.subheader("Executive Summary")
        st.write(st.session_state.summary)
        
    with tab2:
        st.subheader("Interactive Knowledge Check")
        
        # 1. Button to generate the quiz JSON
        if st.button("Generate Quiz Now"):
            with st.spinner("Crafting your personalized quiz..."):
                quiz_json_str = st.session_state.brain.generate_quiz(st.session_state.docs)
                try:
                    # Parse the string into a Python list of dictionaries
                    st.session_state.quiz_data = json.loads(quiz_json_str)
                except Exception as e:
                    st.error("Failed to parse quiz format. Please try generating again.")
        
        # 2. Render the interactive quiz if the data exists
        if st.session_state.get("quiz_data"):
            with st.form("quiz_form"):
                user_answers = {}
                for i, q in enumerate(st.session_state.quiz_data):
                    st.write(f"**Q{i+1}: {q['question']}**")
                    # index=None ensures no option is selected by default
                    user_answers[i] = st.radio("Select an answer:", q['options'], key=f"q_{i}", index=None)
                    st.markdown("---")
                
                # Submit button for the whole quiz
                submitted_quiz = st.form_submit_button("Submit Answers")
                
                # 3. Grade the quiz and show explanations
                if submitted_quiz:
                    score = 0
                    for i, q in enumerate(st.session_state.quiz_data):
                        if user_answers[i] == q['answer']:
                            score += 1
                            st.success(f"✅ **Q{i+1} Correct!** {q['explanation']}")
                        else:
                            st.error(f"❌ **Q{i+1} Incorrect.** You chose '{user_answers[i]}'. The correct answer is '{q['answer']}'.\n\n*Explanation:* {q['explanation']}")
                    
                    st.info(f"🏆 **Final Score: {score} / {len(st.session_state.quiz_data)}**")
                
    with tab3:
        st.subheader("Ask Lumina")
        
        # Initialize chat history array if it doesn't exist
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Render previous messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Streamlit's native chat input (provides the text box and the send button automatically)
        if prompt := st.chat_input("Ask a question about the material..."):
            
            # 1. Display user's prompt in the UI and save to history
            st.chat_message("user").markdown(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})

            # 2. Generate response from the LLM
            with st.spinner("Thinking..."):
                answer = st.session_state.brain.chat(prompt, st.session_state.vector_db)
                
            # 3. Display AI response in the UI and save to history
            with st.chat_message("assistant"):
                st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})