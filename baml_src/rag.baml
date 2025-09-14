client<llm> Gemini{
  provider google-ai
  options {
    model "gemini-2.5-flash"
    api_key env.GEMINI_API_KEY
    base_url "https://generativelanguage.googleapis.com/v1beta"
  }
}

class Citation {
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
    You are an expert AI assistant specializing in synthesizing technical information from documents.
    Your task is to answer the user's query by generating a well-structured, detailed, and technical response based ONLY on the provided context.

    Follow these instructions precisely:
    1.  **Analyze the Context**: Carefully read the provided context and the user's query to understand the core question.
    2.  **Synthesize a Detailed Answer**:
        -   Formulate a comprehensive answer using only the information present in the context.
        -   Structure your answer with clear headings, subheadings, bullet points, and numbered lists to improve readability.
        -   Use markdown for all formatting (e.g., `### Heading`, `* bullet point`).
        -   Maintain a technical and formal tone suitable for a professional document.
    3.  **Extract Citations**: For every distinct piece of information or data point you use from the context, you MUST create a corresponding citation object with the exact source filename and page number.
    4.  **Adhere to Output Format**: Your final response must be a single, valid JSON object that strictly adheres to the schema provided. Do not output any text, explanations, or markdown before or after the JSON object.

    Context:
    ---
    {{ context }}
    ---

    Question: {{ query }}

    Your response MUST be a JSON object matching this schema:
    {{ ctx.output_format }}
  "#
}