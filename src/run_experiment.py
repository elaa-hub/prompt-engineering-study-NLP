import pandas as pd
from tqdm import tqdm
from pathlib import Path

# -------- Paths --------
DATA_PATH = Path("data/wikipedia.csv")
PROMPTS_DIR = Path("prompts")
RESULTS_PATH = Path("results/summaries.csv")

# -------- Load data --------
def load_texts():
 
    return pd.read_csv(DATA_PATH)

# -------- Load prompts --------
def load_prompts():
    """
    Load all prompt templates from the prompts directory.
    """
    prompts = {}
    for prompt_file in PROMPTS_DIR.glob("*.txt"):
        with open(prompt_file, "r", encoding="utf-8") as f:
            prompts[prompt_file.stem] = f.read()
    return prompts

# -------- Dummy model function --------
def generate_summary(prompt, text):
    if "bullet" in prompt.lower():
        return "- " + text.split(".")[0] + "."
    elif "short" in prompt.lower():
        return " ".join(text.split()[:15]) + "..."
    elif "expert" in prompt.lower():
        return "From an academic perspective, " + text.split(".")[0] + "."
    else:
        return text.split(".")[0] + "."


# -------- Main experiment --------
def run_experiment():
    texts_df = load_texts()
    prompts = load_prompts()

    results = []

    for _, row in tqdm(texts_df.iterrows(), total=len(texts_df), desc="Processing texts"):
        text_id = row["id"]
        text = row["text"]

        for prompt_name, prompt_template in prompts.items():
            summary = generate_summary(prompt_template, text)

            results.append({
                "text_id": text_id,
                "prompt_type": prompt_name,
                "summary": summary,
                "word_count": len(summary.split())
            })

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_PATH, index=False)

    print("Experiment completed. Results saved to:", RESULTS_PATH)

# -------- Run script --------
if __name__ == "__main__":
    run_experiment()
