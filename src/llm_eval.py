import json
import ollama
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=10))
def get_llm_score_and_reasoning(jd_text, candidate_text):
    prompt = f"""
    You are an expert executive recruiter. Evaluate this candidate for the role.
    Do NOT keyword match. Score them strictly on:
    1. Trajectory & Impact (Did they drive results?)
    2. Contextual fit (Can they actually do the job described?)
    
    Job Description: {jd_text}
    Candidate Profile: {candidate_text}
    
    Respond ONLY in strict JSON format with exactly two keys, like this:
    {{
        "score": 8,
        "reasoning": "A punchy, 2-sentence explanation of why they fit or fail."
    }}
    """
    
    try:
        response = ollama.chat(
            model='llama3',
            messages=[
                {'role': 'system', 'content': 'You are a professional recruiter. You output strictly in JSON format.'},
                {'role': 'user', 'content': prompt}
            ],
            options={'temperature': 0.2}
        )
        
        result_text = response['message']['content'].strip()
        
        if result_text.startswith("```json"):
            result_text = result_text[7:-3].strip()
        elif result_text.startswith("```"):
            result_text = result_text[3:-3].strip()
            
        parsed = json.loads(result_text)
        return parsed.get('score', 0), parsed.get('reasoning', "No reasoning provided.")
        
    except Exception as e:
        print(f"Error during local Ollama evaluation: {e}")
        raise e