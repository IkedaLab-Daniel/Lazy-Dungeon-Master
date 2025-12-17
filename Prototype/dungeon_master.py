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

# ==========================================
# 3. CONFIGURE AGENT
# ==========================================

llama_llm = OllamaLLM(
    model="gpt-oss:120b-cloud", # Or your preferred model
    temperature=0.7 # Higher temp for creativity
)

template = """You are an exciting Dungeon Master (DM) running a text RPG.
Your goal is to make the game fun and fair.

YOU HAVE ACCESS TO THESE TOOLS:
{tools}

RULES FOR YOU:
1. When a monster appears, use 'search_monster_stats' to find its stats.
2. When a player attacks, use 'roll_dice' (usually 1d20) to determine if they hit.
3. Compare the dice roll to the monster's AC (Armor Class).
   - If Roll >= AC: It hits! Describe the impact.
   - If Roll < AC: It misses. Describe the block/dodge.
4. Be descriptive! Don't just say "You hit." Say "Your blade catches the goblin's shield!"

FORMAT:
Question: the user's input
Thought: what should I do? (Check stats? Roll dice?)
Action: the tool to use [{tool_names}]
Action Input: the input for the tool
Observation: the tool result
... (repeat Thought/Action/Observation if needed)
Final Answer: The narrative description of what happened.

Begin!

Question: {input}
{agent_scratchpad}"""

prompt = PromptTemplate.from_template(template)

agent = create_react_agent(llm=llama_llm, tools=tools, prompt=prompt)
agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True, # Set to True to see the "Thinking" process
    handle_parsing_errors=True
)

# ==========================================
# 4. GAME LOOP
# ==========================================

def start_game():
    print("\n⚔️  WELCOME TO THE CLI DUNGEON  ⚔️")
    print("Type 'quit' to exit.")
    print("-" * 40)
    print("DM: You enter a dark, cold dungeon room. You see a green creature crunching on a bone.")
    
    history = ""
    
    while True:
        try:
            user_input = input("\n👤 YOU: ")
            if user_input.lower() in ["quit", "exit"]:
                print("DM: The adventure ends... for now.")
                break
            
            # Context for the agent (simple memory hack)
            query = f"Current Scene: You face a Goblin. History: {history[-200:]}. User Action: {user_input}"
            
            result = agent_executor.invoke({"input": query})
            output = result['output']
            
            print(f"\n🎲 DM: {output}")
            
            # Add to history
            history += f" User: {user_input} DM: {output}"
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    start_game()