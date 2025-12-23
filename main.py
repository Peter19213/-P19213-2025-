from pathlib import Path
from .config import Config
from .llm import OpenRouterLLM
from .agents import PlannerAgent, RetrieverAgent, WriterAgent, CriticAgent

def run():
    cfg = Config()
    llm = OpenRouterLLM(cfg)

    planner = PlannerAgent(llm)
    retriever = RetrieverAgent(Path(__file__).resolve().parent.parent / "docs")
    writer = WriterAgent(llm)
    critic = CriticAgent(llm)

    print("=== Student Multi-Agent Helper ===")
    print("Model:", cfg.model)
    print("Γράψε 'exit' για έξοδο")
    print()

    while True:
        q = input("Ερώτηση> ").strip()
        if not q:
            continue
        if q.lower() == "exit":
            print("Bye!")
            break

        plan = planner.plan(q)
        chunks = retriever.retrieve(q) if plan.needs_retrieval else []
        draft = writer.write(q, plan, chunks if chunks else None)
        final = critic.review(q, draft)

        print("\n--- Τελική απάντηση ---")
        print(final)
        print("\n-----------------------\n")

if __name__ == "__main__":
    run()
