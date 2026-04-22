import os
from difflib import get_close_matches
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import truststore
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
truststore.inject_into_ssl()


def get_github_chat_model(model: str = "gpt-4o-mini", temperature: float = 0.2) -> ChatOpenAI:
	"""Return a LangChain chat model configured for GitHub Models."""
	github_token = os.getenv("GITHUB_TOKEN")
	if not github_token:
		raise ValueError("Missing GITHUB_TOKEN environment variable.")

	# GitHub Models uses an OpenAI-compatible API surface.
	return ChatOpenAI(
		model=model,
		temperature=temperature,
		api_key=github_token,
		base_url="https://models.inference.ai.azure.com",
	)


# ===== Business Q&A Training Functions =====

def load_qa_training_data(file_path: str) -> pd.DataFrame:
	"""Load Q&A training data from Excel or CSV file"""
	try:
		if file_path.endswith('.xlsx'):
			df = pd.read_excel(file_path)
		elif file_path.endswith('.csv'):
			df = pd.read_csv(file_path)
		else:
			raise ValueError("File must be .xlsx or .csv")
		
		# Ensure required columns exist
		if 'question' not in df.columns or 'answer' not in df.columns:
			# Try case-insensitive column matching
			df.columns = df.columns.str.lower().str.strip()
			if 'question' not in df.columns or 'answer' not in df.columns:
				raise ValueError("File must contain 'question' and 'answer' columns")
		
		df = df.dropna(subset=['question', 'answer'])
		df = df.reset_index(drop=True)
		return df
	except Exception as e:
		print(f"Error loading Q&A data: {e}")
		return pd.DataFrame(columns=['question', 'answer'])


def find_similar_qa(user_question: str, qa_dataframe: pd.DataFrame, top_k: int = 3) -> list:
	"""Find similar Q&A pairs using TF-IDF + Cosine Similarity"""
	if qa_dataframe.empty:
		return []
	
	questions = qa_dataframe['question'].tolist()
	questions.append(user_question)
	
	try:
		vectorizer = TfidfVectorizer(stop_words='english', lowercase=True, ngram_range=(1, 2))
		tfidf_matrix = vectorizer.fit_transform(questions)
		
		# Cosine similarity between user question and training questions
		cosine_sim = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
		
		# Get top K similar questions
		top_indices = cosine_sim[0].argsort()[-top_k:][::-1]
		
		results = []
		for idx in top_indices:
			similarity_score = float(cosine_sim[0, idx])
			if similarity_score > 0.05:  # Keep a low threshold for short business queries
				results.append({
					'question': questions[idx],
					'answer': qa_dataframe.iloc[idx]['answer'],
					'similarity': similarity_score
				})
		
		return results
	except Exception as e:
		print(f"Error in similarity matching: {e}")
		return []


def _normalize_text(value: str) -> str:
	"""Normalize text for robust exact matching."""
	if not isinstance(value, str):
		return ""
	clean = value.lower().strip()
	for ch in ["?", ".", ",", "!", ":", ";", "'", '"', "(", ")", "-"]:
		clean = clean.replace(ch, " ")
	return " ".join(clean.split())


def _build_question_vocabulary(questions: pd.Series) -> set:
	"""Build a vocabulary from training questions for typo correction."""
	vocab = set()
	for item in questions.astype(str):
		for token in _normalize_text(item).split():
			if len(token) > 2:
				vocab.add(token)
	return vocab


def _correct_user_question(user_question: str, vocabulary: set) -> str:
	"""Lightweight spelling correction using known question vocabulary."""
	tokens = _normalize_text(user_question).split()
	corrected = []
	for token in tokens:
		if token in vocabulary or len(token) <= 2:
			corrected.append(token)
			continue
		match = get_close_matches(token, list(vocabulary), n=1, cutoff=0.72)
		corrected.append(match[0] if match else token)
	return " ".join(corrected)


INTENT_KEYWORDS = {
	"create": ["create", "new", "add"],
	"change": ["change", "modify", "update", "edit"],
	"display": ["display", "view", "see", "show"],
	"search": ["search", "find", "lookup", "list"],
	"history": ["history", "past", "changes", "audit"],
	"upload": ["upload", "mass", "bulk"],
	"distribution": ["distribution", "distribute", "push"],
	"status": ["status", "proc", "finl", "rele"],
}

SMALL_TALK_KEYWORDS = {
	"hi", "hello", "hey", "thanks", "thank", "ok", "okay", "bye", "goodbye", "how", "are", "you"
}


def _detect_intent(user_question: str) -> str | None:
	"""Detect high-level user intent from normalized text with typo tolerance."""
	text = _normalize_text(user_question)
	tokens = text.split()
	if not tokens:
		return None

	scores = {intent: 0.0 for intent in INTENT_KEYWORDS}
	for token in tokens:
		for intent, keywords in INTENT_KEYWORDS.items():
			if token in keywords:
				scores[intent] += 1.0
				continue
			match = get_close_matches(token, keywords, n=1, cutoff=0.72)
			if match:
				scores[intent] += 0.8

	best_intent = max(scores, key=scores.get)
	return best_intent if scores[best_intent] > 0 else None


def _filter_candidates_by_intent(qa_dataframe: pd.DataFrame, intent: str | None) -> pd.DataFrame:
	"""Reduce candidate set to intent-relevant questions to avoid random wrong mappings."""
	if qa_dataframe.empty or not intent or intent not in INTENT_KEYWORDS:
		return qa_dataframe

	keywords = INTENT_KEYWORDS[intent]
	pattern = "|".join(keywords)
	question_hits = qa_dataframe["question"].astype(str).str.lower().str.contains(pattern, regex=True)
	answer_hits = qa_dataframe["answer"].astype(str).str.lower().str.contains(pattern, regex=True)
	filtered = qa_dataframe[question_hits | answer_hits]
	return filtered if not filtered.empty else qa_dataframe


def _is_small_talk(user_question: str) -> bool:
	"""Return True for simple general-chat prompts that should bypass business mapping."""
	tokens = _normalize_text(user_question).split()
	if not tokens:
		return True
	if len(tokens) <= 3 and all(token in SMALL_TALK_KEYWORDS for token in tokens):
		return True
	return False


def _find_best_match_hybrid(user_question: str, qa_dataframe: pd.DataFrame) -> dict | None:
	"""Find best match using combined word and char n-gram similarity."""
	if qa_dataframe.empty:
		return None

	intent = _detect_intent(user_question)
	candidates = _filter_candidates_by_intent(qa_dataframe, intent)
	questions = candidates["question"].astype(str).tolist()
	user_norm = _normalize_text(user_question)
	vocab = _build_question_vocabulary(candidates["question"])
	user_corrected = _correct_user_question(user_norm, vocab)

	word_vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
	char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)

	word_matrix = word_vectorizer.fit_transform(questions + [user_corrected])
	char_matrix = char_vectorizer.fit_transform(questions + [user_corrected])

	word_scores = cosine_similarity(word_matrix[-1], word_matrix[:-1]).flatten()
	char_scores = cosine_similarity(char_matrix[-1], char_matrix[:-1]).flatten()

	combined_scores = 0.6 * word_scores + 0.4 * char_scores
	best_idx = int(combined_scores.argmax())
	best_score = float(combined_scores[best_idx])

	return {
		"question": questions[best_idx],
		"answer": str(candidates.iloc[best_idx]["answer"]),
		"similarity": best_score,
		"normalized_input": user_corrected,
		"intent": intent,
	}


def answer_with_qa_training(user_question: str, qa_file_path: str = None) -> str:
	"""Answer user question using mapped business Q&A data."""
	
	# Load training data
	if qa_file_path is None:
		qa_file_path = os.path.join(os.path.dirname(__file__), 'business_qa.xlsx')
	
	qa_data = load_qa_training_data(qa_file_path)
	if qa_data.empty:
		return "No mapped transaction found in knowledge base."

	# Exact normalized match first (deterministic answer).
	normalized_user_question = _normalize_text(user_question)
	qa_data = qa_data.copy()
	qa_data["_normalized_question"] = qa_data["question"].astype(str).map(_normalize_text)
	exact_match = qa_data[qa_data["_normalized_question"] == normalized_user_question]
	if not exact_match.empty:
		return str(exact_match.iloc[0]["answer"])

	# Use hybrid similarity for typo-tolerant matching.
	best_match = _find_best_match_hybrid(user_question, qa_data)
	if best_match:
		min_similarity = 0.24 if best_match.get("intent") else 0.45
		if best_match["similarity"] >= min_similarity:
			return best_match["answer"]

	return "No mapped transaction found in knowledge base."


def answer_with_llm_enrichment(user_question: str, qa_file_path: str = None, model: str = "gpt-4o-mini") -> str:
	"""Find mapped transaction answer from CSV, then pass it to GPT to generate a richer conversational response."""
	business_answer = answer_with_qa_training(user_question, qa_file_path)

	if business_answer == "No mapped transaction found in knowledge base.":
		# No mapping found — let LLM answer freely.
		return run_prompt(user_question, model=model)

	# Pass matched CSV answer as context to LLM for enriched output.
	prompt = f"""You are a helpful business system assistant.

The user asked: {user_question}

The knowledge base found this matched answer:
{business_answer}

Using this as your source of truth, generate a clear, professional, and helpful response.
Always include the exact transaction code (e.g. YHDCS1N) in your answer.
Do not add information that is not in the matched answer."""

	llm = get_github_chat_model(model=model)
	response = llm.invoke(prompt)
	return response.content if hasattr(response, "content") else str(response)


def answer_business_or_general(user_question: str, qa_file_path: str = None, model: str = "gpt-4o-mini", use_llm_enrichment: bool = False) -> str:
	"""Route business queries to mapping; route general queries to LLM chat."""
	if _is_small_talk(user_question):
		return run_prompt(user_question, model=model)

	if use_llm_enrichment:
		return answer_with_llm_enrichment(user_question, qa_file_path, model=model)

	business_answer = answer_with_qa_training(user_question, qa_file_path)
	if business_answer != "No mapped transaction found in knowledge base.":
		return business_answer

	return run_prompt(user_question, model=model)



def run_prompt(prompt: str, model: str = "gpt-4o-mini") -> str:
	"""Run prompt using GitHub Models"""
	# System instruction to prevent AI from mentioning typos
	system_instruction = """You are a helpful AI assistant. Answer the user's question directly without mentioning or correcting typos, spelling errors, or grammar mistakes. Just respond naturally to what they're asking about."""
	
	final_prompt = f"{system_instruction}\n\nUser: {prompt}"
	
	llm = get_github_chat_model(model=model)
	response = llm.invoke(final_prompt)
	return response.content if hasattr(response, "content") else str(response)


# ===== Supply Chain Scenarios =====

def analyze_inventory(inventory_data: str) -> str:
	"""Analyze inventory levels and suggest optimization"""
	system_instruction = """You are a helpful AI assistant. Analyze the provided inventory data and give recommendations. Do not mention typos or spelling errors in the user's input. Just respond naturally."""
	
	prompt = f"""{system_instruction}

Analyze this inventory data and suggest optimization:
{inventory_data}

Provide:
1. Current stock health
2. Reorder points
3. Potential stockout risks
4. Optimization recommendations"""
	llm = get_github_chat_model()
	response = llm.invoke(prompt)
	return response.content if hasattr(response, "content") else str(response)


def forecast_demand(historical_data: str) -> str:
	"""Forecast demand based on historical data"""
	system_instruction = """You are a helpful AI assistant. Analyze the provided sales data and forecast demand. Do not mention typos or spelling errors. Just respond naturally."""
	
	prompt = f"""{system_instruction}

Based on this historical sales data, forecast next quarter demand:
{historical_data}

Provide:
1. Demand forecast
2. Confidence level
3. Peak seasons
4. Risk factors"""
	llm = get_github_chat_model()
	response = llm.invoke(prompt)
	return response.content if hasattr(response, "content") else str(response)


def optimize_logistics(supplier_data: str) -> str:
	"""Optimize supplier and logistics routes"""
	system_instruction = """You are a helpful AI assistant. Optimize logistics and supplier selection. Do not mention typos or spelling errors. Just respond naturally."""
	
	prompt = f"""{system_instruction}

Optimize logistics and supplier selection:
{supplier_data}

Provide:
1. Best supplier options
2. Cost analysis
3. Delivery time optimization
4. Risk mitigation"""
	llm = get_github_chat_model()
	response = llm.invoke(prompt)
	return response.content if hasattr(response, "content") else str(response)


def detect_supply_chain_risks(supply_chain_data: str) -> str:
	"""Detect risks in supply chain"""
	system_instruction = """You are a helpful AI assistant. Analyze supply chain data for risks. Do not mention typos or spelling errors. Just respond naturally."""
	
	prompt = f"""{system_instruction}

Analyze supply chain for risks:
{supply_chain_data}

Provide:
1. Identified risks
2. Risk severity
3. Impact assessment
4. Mitigation strategies"""
	llm = get_github_chat_model()
	response = llm.invoke(prompt)
	return response.content if hasattr(response, "content") else str(response)


