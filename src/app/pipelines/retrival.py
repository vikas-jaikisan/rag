import re
import os
import tempfile
from typing import List, Dict, Any, Optional
import uuid
from fastapi import UploadFile
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from src.app.utility.logger import logging
from src.app.utility.exceptions import CustomException
import supabase
from src.app.utility.llm import llm
from langchain.prompts import PromptTemplate

class RetrievalSystem:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",
            encode_kwargs={"normalize_embeddings": True}
        )
        self.supabase_client = supabase.create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
    
    def search(self, query: str, limit: int = 5, min_similarity: float = 0.25, synthesize: bool = True):
        """Unified search using hybrid approach with optional LLM synthesis"""
        try:
            logging.info(f"Processing search: '{query}'")
            
            # 1. Get exact search results
            exact_matches = self._exact_search(query, limit)
            logging.info(f"Found {len(exact_matches)} exact matches")
            
            # 2. Get semantic search results
            semantic_matches = self._semantic_search(query, min_similarity, limit)
            logging.info(f"Found {len(semantic_matches)} semantic matches")
            
            # 3. Combine and rank results
            results = self._combine_search_results(exact_matches, semantic_matches)
            logging.info(f"Combined into {len(results)} results")
            
            # 4. Filter by version precedence
            results = self._filter_by_version_precedence(results)
            logging.info(f"Final results after version filtering: {len(results)}")
            
            # 5. Format for presentation
            formatted_results = self._format_results(results)
            
            if not synthesize or not formatted_results:
                return {"matches": formatted_results}
            
            # LLM synthesis
            try:
                prompt_template = """
                You are a company assistant specializing in interpreting company handbooks, policies, and official documents.
                Your task is to answer the question using ONLY the provided context below. 
                Structure your answer clearly with headings, bullet points, or numbered lists where appropriate.
                Ensure your response is thorough and elaborates on relevant details from the context.
                For every statement or rule referenced, include precise citations in parentheses, specifying the document name and page number (e.g., [Handbook.pdf, p.12]).
                At the end of your answer, provide a summary list of all documents and page numbers cited.
                Context:
                {context}
                Question: {input}
                Answer (with structured explanation and citations):
                """
                prompt = PromptTemplate(template=prompt_template, input_variables=["context", "input"])
                context_parts = []
                for i, m in enumerate(formatted_results):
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
                    "matches": formatted_results,
                    "answer": answer.content if hasattr(answer, 'content') else str(answer)
                }
            except Exception as e:
                logging.error(f"Error during LLM answer generation: {str(e)}")
                fallback = f"Error generating answer: {str(e)}. Here are the most relevant sections:"
                return {"matches": formatted_results, "answer": fallback}
        except Exception as e:
            logging.error(f"Search error: {str(e)}")
            return {"matches": []}
    

    def _exact_search(self, query: str, limit: int):
        """Perform exact text search with Postgres text search"""
        try:
            result = self.supabase_client.rpc(
                'search_document_chunks_improved',
                {
                    'query_text': query,
                    'match_count': limit * 2  # Get more for ranking
                }
            ).execute()
            
            if result.data:
               
                if len(result.data) > 0:
                    sample = result.data[0]
                    logging.info(f"Sample exact match: {sample['content'][:50]}...")
                
                # Enriching with document metadata
                return self._enrich_results_with_metadata(result.data)
            return []
        except Exception as e:
            logging.error(f"Exact search error: {str(e)}")
            return []
    
    def _semantic_search(self, query: str, min_similarity: float, limit: int):
        """Perform semantic search with vector embeddings"""
        try:
            # query embedding
            query_embedding = self.embeddings.embed_query(query)
            
            # Searching using vector similarity
            result = self.supabase_client.rpc(
                'match_documents',
                {
                    'query_embedding': query_embedding,
                    'match_threshold': min_similarity,
                    'match_count': limit * 2  # Get more for ranking
                }
            ).execute()
            
            if result.data:
                if len(result.data) > 0:
                    sample = result.data[0]
                    logging.info(f"Sample semantic match (sim={sample.get('similarity', 0):.3f}): {sample['content'][:50]}...")
                
                # Enrich with document metadata
                return self._enrich_results_with_metadata(result.data)
            return []
        except Exception as e:
            logging.error(f"Semantic search error: {str(e)}")
            return []
    

    def _enrich_results_with_metadata(self, results):
        """Enrich search results with document metadata"""
        enriched_results = []
        
        for result in results:
            # Getting metadata
            doc_id = result['document_id']
            doc_result = self.supabase_client.table('documents').select('*').eq('id', doc_id).execute()
            
            if doc_result.data:
                doc_metadata = doc_result.data[0]
                
                # this will be the final document 
                enriched_result = {
                    'chunk_id': result['id'],
                    'document_id': doc_id,
                    'content': result['content'],
                    'page_number': result['page_number'],
                    'section': result['section'],
                    'subsection': result['subsection'],
                    'filename': doc_metadata['filename'],
                    'version': doc_metadata['version'],
                    'is_current': doc_metadata['is_current'],
                    'similarity': result.get('similarity', 0.0)
                }
                
                enriched_results.append(enriched_result)
        return enriched_results
    

    
    def _combine_search_results(self, exact_matches, semantic_matches):
        """Combine and rank search results from different methods"""
        # To store unique results by chunk_id
        combined = {}
        
        # Process exact matches (boost their score)
        for match in exact_matches:
            chunk_id = match['chunk_id']
            match['score'] = 0.75  # Base score for exact matches
            combined[chunk_id] = match
        
        # Process semantic matches (use similarity as score)
        for match in semantic_matches:
            chunk_id = match['chunk_id']
            if chunk_id in combined:
                # Boost score for items found by both methods
                combined[chunk_id]['score'] = max(combined[chunk_id]['score'], match['similarity']) + 0.1
                combined[chunk_id]['similarity'] = match['similarity']
            else:
                match['score'] = match['similarity']
                combined[chunk_id] = match
        
        # Convert back to list and sort by score
        results = list(combined.values())
        results.sort(key=lambda x: x['score'], reverse=True)
        
        return results
    

    def _filter_by_version_precedence(self, results):
        """
        Filters results to show only the most relevant version of a given piece of content.
        If two chunks seem to be the same content from different document versions,
        it prioritizes the one from the 'current' document.
        """
        # A dictionary to track the best version of a piece of content
        # Key: A tuple of (filename_without_version, section, subsection)
        # Value: The best result object seen so far for that key
        best_results_map = {}
        
        for result in results:
            # Normalize the filename to remove version info for accurate grouping
            base_filename = re.sub(r'_v\d+(\.\d+)?', '', result.get('filename', ''))
            
            # Create a key to identify the content's origin
            # We no longer use a fragile content sample here.
            content_key = (
                base_filename,
                result.get('section'),
                result.get('subsection')
            )
            
            # If we haven't seen this content before, or if the new result is a better version, update it
            existing_result = best_results_map.get(content_key)
            if not existing_result:
                best_results_map[content_key] = result
            else:
                # Prioritization logic: 'is_current' is the most important factor
                is_current = result.get('is_current', False)
                existing_is_current = existing_result.get('is_current', False)
                
                # The new result is better if it's 'current' and the old one isn't
                if is_current and not existing_is_current:
                    best_results_map[content_key] = result
                # If both are 'current' or both are not, we can fall back to the highest score
                elif is_current == existing_is_current and result.get('score', 0) > existing_result.get('score', 0):
                    best_results_map[content_key] = result

        # Return the unique, best-version results, re-sorted by their original score
        filtered_results = list(best_results_map.values())
        filtered_results.sort(key=lambda x: x.get('score', 0), reverse=True)
        
        return filtered_results


        
    def _format_results(self, results):
        """Format results for presentation with proper citations"""
        formatted_results = []
        
        for result in results:
            # Extract just the section title (first 50 chars max)
            section_title = self._extract_section_title(result.get('section', ''))
            subsection_title = self._extract_section_title(result.get('subsection', ''))
            
            # Create concise citation
            citation = f"{result.get('filename', 'Unknown document')}"
            if result.get('version') and result.get('version') != 'string':
                citation += f", v{result.get('version')}"
            if result.get('page_number'):
                citation += f", p.{result.get('page_number')}"
            if section_title:
                citation += f", §{section_title}"
            if subsection_title:
                citation += f", {subsection_title}"
            
            formatted_result = {
                'text': result['content'],
                'metadata': {
                    'filename': result.get('filename', 'Unknown'),
                    'page_number': result.get('page_number'),
                    'section': section_title,
                    'subsection': subsection_title,
                    'version': result.get('version'),
                    'citation': citation,
                    'relevance': round(result.get('score', 0) * 100)
                }
            }
            
            formatted_results.append(formatted_result)
        
        return formatted_results

    def _extract_section_title(self, text):
        """Extract a clean section title from potentially longer text"""
        if not text:
            return ""
        
        # If text contains a period or colon, take only what's before it
        title_match = re.match(r'^([\d\.]+\s*[A-Za-z][^\.:]*)[\.:](.*)', text)
        if title_match:
            return title_match.group(1).strip()
        
        # Otherwise limit to first 50 characters or first sentence
        text = text.split('\n')[0].split('. ')[0]
        return text[:50].strip()