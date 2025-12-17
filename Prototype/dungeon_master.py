import os
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_core.tools import Tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import CharacterTextSplitter
import random

# ==========================================
# 1. SETUP THE "MONSTER MANUAL" (RAG DATA)
# ==========================================
def setup_knowledge_base():
    """ Create a temp monster manual and indexes it """

    manual_content = """
    MONSTER MANUAL - LEVEL 1
    
    GOBLIN:
    - Description: Small, green, and annoying. Wears leather scraps.
    - HP (Health): 15
    - AC (Armor Class): 12 (Easy to hit)
    - Attacks: Rusty Dagger (+4 to hit, 1d6 damage)
    - Weakness: Loud noises.
    
    SKELETON:
    - Description: A pile of bones held together by dark magic.
    - HP (Health): 13
    - AC (Armor Class): 15 (Hard to hit, no flesh)
    - Attacks: Shortbow (+3 to hit, 1d6 damage)
    - Weakness: Bludgeoning weapons (clubs, hammers).
    
    ORC WARRIOR:
    - Description: Large, muscular, and angry. Wields a greataxe.
    - HP (Health): 30
    - AC (Armor Class): 13
    - Attacks: Greataxe (+5 to hit, 1d12 damage)
    """

    with open("monster_manual.txt", "w") as f:
        f.write(manual_content)

    print("Loading monster manual...")
    loader = TextLoader("monster_manual.txt")
    document = loader.load()

    # > Split text
    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=0)
    docs = text_splitter.split_documents(document)

    # > Create vector store
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma.from_documents(docs, embeddings)
    return db.as_retriever()

# > init retriever
retriever = setup_knowledge_base()

# ==========================================
# 2. DEFINE TOOLS
# ==========================================

def search_monster_stats(query: str) -> str:
    """Useful for finding stats like HP, AC, and attacks for monsters.
    Input: The name of the monster (e.g., 'Goblin stats')."""
    try:
        results = retriever.invoke(query)
        if results:
            return "\n".join([doc.page_content for doc in results])
        return "No entry found in the Monster Manual."
    except Exception as e:
        return f"Error searching manual: {str(e)}"
    
def roll_dice(dice_string: str) -> str:
    """Rolls dice in 'NdS' format (e.g., '1d20', '2d6').
    Use this for attack rolls, damage rolls, or skill checks.
    """
    try:
        # Clean input (remove spaces/quotes)
        dice_string = dice_string.strip().replace("'", "").replace('"', "")
        
        if "d" not in dice_string:
            return "Error: Use format 'NdS' (e.g. 1d20)"
            
        num_str, sides_str = dice_string.split("d")
        num = int(num_str) if num_str else 1
        sides = int(sides_str)
        
        rolls = [random.randint(1, sides) for _ in range(num)]
        total = sum(rolls)
        
        return f"Rolled {dice_string}: {rolls} -> Total: {total}"
    except Exception as e:
        return f"Error rolling dice: {str(e)}"
    
tools = [
    Tool(
        name="search_monster_stats",
        func=search_monster_stats,
        description="Look up monster stats (HP, AC, Attacks). Always check this before combat."
    ),
    Tool(
        name="roll_dice",
        func=roll_dice,
        description="Roll dice for attacks or damage. Input: '1d20', '2d6', etc."
    )
]