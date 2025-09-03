import os
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
import supabase
from langchain_huggingface import HuggingFaceEmbeddings
from src.app.utility.llm import llm
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from src.app.utility.exceptions import CustomException
from src.app.utility.logger import logging
import sys

load_dotenv()

# Initialize Supabase client
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")
supabase_client = supabase.create_client(supabase_url, supabase_key)

# Initialize embeddings model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

class Retrieval_Pipeline:
    def __init__(self):
        pass
    
    def format_citation(self, match: Dict[str, Any]) -> str:
        """Format citation details from a match"""
        citation = f"Document: {match.get('filename', 'Unknown')}"
        
        if match.get('version'):
            citation += f", Version: {match['version']}"
        
        if match.get('page_number'):
            citation += f", Page: {match['page_number']}"
            
        if match.get('section'):
            citation += f", Section: {match['section']}"
            
        if match.get('subsection'):
            citation += f", Subsection: {match['subsection']}"
            
        return citation
    
    def exact_search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        logging.info(f"Running exact search for query: '{query}' with limit: {limit}")
        try:
            result = supabase_client.rpc(
                'search_document_chunks',
                {
                    'query_text': query,
                    'match_count': limit
                }
            ).execute()
            if not result.data:
                logging.info("No exact matches found.")
                return []
            logging.info(f"Found {len(result.data)} exact matches.")
            return self._process_results(result.data)
        except Exception as e:
            logging.error(f"Error during exact search: {str(e)}")
            raise CustomException(f"Error during exact search", error_detail=sys)

    def semantic_search(self, query: str, similarity_threshold: float = 0.3, limit: int = 5) -> List[Dict[str, Any]]:
        logging.info(f"Running semantic search for query: '{query}' with threshold: {similarity_threshold} and limit: {limit}")
        try:
            query_embedding = embeddings.embed_query(query)
            result = supabase_client.rpc(
                'match_documents',
                {
                    'query_embedding': query_embedding,
                    'match_threshold': similarity_threshold,
                    'match_count': limit
                }
            ).execute()
            if not result.data:
                logging.info("No semantic matches found.")
                return []
            logging.info(f"Found {len(result.data)} semantic matches.")
            return self._process_results(result.data)
        except Exception as e:
            logging.error(f"Error during semantic search: {str(e)}")
            raise CustomException(f"Error during semantic search", error_detail=sys)

    def _process_results(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process and enrich search results with document metadata"""
        processed_results = []
        
        for result in results:
            # Get document metadata
            doc_result = supabase_client.table('documents').select('*').eq('id', result['document_id']).execute()
            
            if doc_result.data:
                doc_metadata = doc_result.data[0]
                
                processed_result = {
                    'chunk_id': result['id'],
                    'document_id': result['document_id'],
                    'text': result['content'],
                    'page_number': result['page_number'],
                    'section': result['section'],
                    'subsection': result['subsection'],
                    'filename': doc_metadata['filename'],
                    'description': doc_metadata['description'],
                    'version': doc_metadata['version'],
                    'is_current': doc_metadata['is_current'],
                    'similarity': result.get('similarity', 1.0)
                }
                
                processed_results.append(processed_result)
        
        return processed_results
    
    
    def answer_query(self, query: str, k: int = 5, synthesize: bool = True, 
                    search_type: str = "hybrid", exact_match_bonus: float = 0.1) -> Dict[str, Any]:
        logging.info(f"Answering query: '{query}' with k={k}, synthesize={synthesize}, search_type={search_type}, exact_match_bonus={exact_match_bonus}")
        try:
            matches = []
            if search_type == "exact" or search_type == "hybrid":
                exact_matches = self.exact_search(query, limit=k)
                if search_type == "exact":
                    matches = exact_matches
            if search_type == "semantic" or search_type == "hybrid":
                semantic_matches = self.semantic_search(query, limit=k)
                if search_type == "semantic":
                    matches = semantic_matches
            if search_type == "hybrid":
                combined_matches = {}
                for match in semantic_matches:
                    match_id = match['chunk_id']
                    combined_matches[match_id] = match
                for match in exact_matches:
                    match_id = match['chunk_id']
                    if match_id in combined_matches:
                        combined_matches[match_id]['similarity'] = min(1.0, combined_matches[match_id]['similarity'] + exact_match_bonus)
                    else:
                        combined_matches[match_id] = match
                        combined_matches[match_id]['similarity'] = 0.8
                matches = list(combined_matches.values())
                matches.sort(key=lambda x: x['similarity'], reverse=True)
                matches = matches[:k]
            filtered_matches = self._filter_by_version_precedence(matches)
            formatted_matches = []
            for match in filtered_matches:
                citation = self.format_citation(match)
                formatted_match = {
                    'text': match['text'],
                    'metadata': {
                        'filename': match.get('filename', 'Unknown'),
                        'page_number': match.get('page_number'),
                        'section': match.get('section'),
                        'subsection': match.get('subsection'),
                        'version': match.get('version'),
                        'citation': citation
                    }
                }
                formatted_matches.append(formatted_match)
            if not synthesize or not formatted_matches:
                logging.info(f"Returning {len(formatted_matches)} matches without synthesis.")
                return {"matches": formatted_matches}
            try:
                prompt_template = """
                You are a company assistant helping with interpreting credit assessment rules and handbooks.
                Answer the question based ONLY on the following context from company handbooks. Include citations when referring to specific rules.
                Context:
                {context}
                Question: {input}
                Answer with citations:
                """
                prompt = PromptTemplate(template=prompt_template, input_variables=["context", "input"])
                context_parts = []
                for i, m in enumerate(formatted_matches):
                    citation = m['metadata']['citation']
                    context_parts.append(f"[{i+1}] {m['text']} (Source: {citation})")
                context = "\n\n".join(context_parts)
                chain_input = {
                    "input": query,
                    "context": context
                }
                answer = llm.invoke(prompt.format(**chain_input))
                logging.info("LLM answer generated successfully.")
                return {
                    "matches": formatted_matches,
                    "answer": answer.content if hasattr(answer, 'content') else str(answer)
                }
            except Exception as e:
                logging.error(f"Error during LLM answer generation: {str(e)}")
                fallback = f"Error generating answer: {str(e)}. Here are the most relevant sections:"
                return {"matches": formatted_matches, "answer": fallback}
        except Exception as e:
            logging.error(f"Error during answer_query: {str(e)}")
            raise CustomException(f"Error during answer_query", error_detail=sys)
    
    
    def _filter_by_version_precedence(self, matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Filter matches to respect version precedence
        - Newer versions of the same section supersede older versions
        """
        # Group by section to identify duplicates
        sections = {}
        
        for match in matches:
            section_key = (match.get('section'), match.get('subsection'))
            
            if section_key not in sections:
                sections[section_key] = []
                
            sections[section_key].append(match)
        
        # For each section, keep only the newest version
        filtered_matches = []
        
        for section_matches in sections.values():
            if len(section_matches) == 1:
                filtered_matches.append(section_matches[0])
            else:
                # Sort by version and is_current flag
                section_matches.sort(
                    key=lambda x: (x.get('is_current', False), x.get('version', '')), 
                    reverse=True
                )
                filtered_matches.append(section_matches[0])
        
        # Re-sort by similarity
        filtered_matches.sort(key=lambda x: x.get('similarity', 0), reverse=True)
        
        return filtered_matches