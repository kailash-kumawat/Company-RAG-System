/*
Step 1: Indexing
1. Load document e.g. pdf, text etc - completed
2. Convert into chunks/pieces - completed
3. Generating vector embedding of chunks - completed
4. Store that embeddings - vector DB - completed

Step 2: Using the chatbot
1. Setup LLM - 
2. Add retrieval step
3. Send user input + relevant info to LLM
4. Congratulation
*/

import { indexTheDocument } from "./prepare.js";

const filePath = "./GTS-docs.pdf";
indexTheDocument(filePath);
