client<llm> Gemini{
  provider google-ai
  options {
    model "gemini-2.5-flash"
    api_key env.GEMINI_API_KEY
    base_url "https://generativelanguage.googleapis.com/v1beta"
  }
}

class Citation {
  citation_number int @description("A unique, sequential number for the citation, starting from 1.")
  source_filename string @description("The full name of the source document file, e.g., 'Handbook_v2.pdf'.")
  page_number int @description("The page number from which the information was extracted.")
}

class SynthesizedAnswer {
  answer_text string @description("The final, synthesized answer to the user's query, formatted with markdown.")
  citations Citation[] @description("A list of all sources used to construct the answer.")
}


function Synthesize(context: string, query: string) -> SynthesizedAnswer {
  client Gemini
  prompt #"
    You are an expert AI assistant specializing in synthesizing technical information from documents, providing Wikipedia-style citations.
    Your task is to answer the user's query by generating a well-structured, detailed, and technical response based ONLY on the provided context.

    Follow these instructions precisely:
    1.  **Analyze the Context**: Carefully read the provided context and the user's query to understand the core question.
    2.  **Synthesize a Detailed Answer with In-text Citations**:
        -   Formulate a comprehensive answer using only the information present in the context.
        -   Structure your answer with clear headings, subheadings, and bullet points using markdown.
        -   At the end of every sentence or claim that is drawn from a source in the context, you MUST add a numbered citation marker in brackets, like `[1]`, `[2]`.
        -   Maintain a technical and formal tone.
    3.  **Generate a Numbered Citation List**:
        -   For each unique source you cite in the text, create a corresponding citation object in the `citations` list.
        -   Assign a sequential `citation_number` to each object, starting from 1. This number MUST match the bracketed number used in the `answer_text`.
        -   If you use the same source multiple times, reuse the same citation number. DO NOT create duplicate entries in the `citations` list for the same source.
    4.  **Adhere to Output Format**: Your final response must be a single, valid JSON object that strictly adheres to the schema provided. Do not output any text or explanations before or after the JSON object.

    Context:
    ---
    {{ context }}
    ---

    Question: {{ query }}

    Your response MUST be a JSON object matching this schema:
    {{ ctx.output_format }}
  "#
}